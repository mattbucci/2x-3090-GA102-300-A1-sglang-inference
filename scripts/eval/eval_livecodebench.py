#!/usr/bin/env python3
"""LiveCodeBench v6, the 60-problem stratified set of the looped-Qwen4 scorecard, against a served model.

Replicates github.com/jasontitus/loopedqwen scripts/vllm_eval_v4_six_arm.py (suite `livecodebench_v6`): the problems
of livecodebench/code_generation_lite `test6.jsonl`, shuffled per difficulty with random.Random(42) in sorted
difficulty order, round(60 * share) of each; its prompt (scripts/eval_public_coding.py build_lcb_prompt), sampling
(temperature 0.6, top-p 0.95, top-k 20, seed 42 + i, reasoning effort xhigh, 28,672 max tokens) and grading (every
public + private test; stdin/stdout compared line-stripped, functional calls compared by value). Differences, all
on the safety side: private tests decode through an unpickler that admits no globals (the field is a pickled str),
and candidate programs run under `python -I` in a scratch directory with an address-space limit.

  eval_livecodebench.py --port 23334 --tag qwen4-t1 --data test6.jsonl --workers 4 --out lcb.json
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import pickle
import random
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import zlib

import requests

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
LCB_IMPORTS = (
    "import sys, math, re, collections, heapq, bisect, itertools, functools, string, random, operator\n"
    "from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\n"
    "from heapq import *\nfrom bisect import *\nfrom math import *\nsys.setrecursionlimit(1 << 25)\n"
)


class _StrOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):  # a pickled str needs no globals; refuse everything else
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def select_60(rows):
    rng = random.Random(42)
    by_diff = {}
    for row in rows:
        by_diff.setdefault(str(row.get("difficulty", "medium")).lower(), []).append(row)
    out = []
    for _, group in sorted(by_diff.items()):
        group = list(group)
        rng.shuffle(group)
        out.extend(group[: max(1, round(60 * len(group) / len(rows)))])
    return out[:60]


def prompt_of(item):
    starter = (item.get("starter_code") or "").strip()
    if starter:
        return ("Solve the following programming problem in Python 3. "
                "Implement the required method inside `class Solution` and return only a single ```python code block.\n\n"
                f"### Problem\n{item['question_content']}\n\n### Starter Code\n```python\n{starter}\n```")
    return ("Solve the following competitive programming problem in Python 3, reading from standard input "
            "and writing to standard output. Return only a single ```python code block.\n\n"
            f"### Problem\n{item['question_content']}")


def tests_of(item):
    tests = list(json.loads(item["public_test_cases"]))
    raw = item["private_test_cases"]
    try:
        priv = json.loads(raw)
    except Exception:
        blob = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        priv = json.loads(_StrOnlyUnpickler(io.BytesIO(blob)).load())
    return tests + list(priv)


def extract_code(content):
    blocks = CODE_BLOCK_RE.findall(content or "")
    if blocks:
        return blocks[-1].strip()
    s = (content or "").strip()
    return s if ("def " in s or "class Solution" in s or "import " in s or "input(" in s) else None


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))


def _run(src, stdin, timeout, cwd):
    return subprocess.run([sys.executable, "-I", "-c", src], input=stdin, capture_output=True, text=True,
                          timeout=timeout, cwd=cwd, preexec_fn=_limit)


def _norm(s):
    return [line.strip() for line in s.strip().splitlines() if line.strip()]


def grade(item, code, timeout_s=12.0):
    if not code:
        return False
    tests = tests_of(item)
    if not tests:
        return False
    with tempfile.TemporaryDirectory(prefix="lcb-") as cwd:
        try:
            if tests[0].get("testtype", "stdin") == "functional":
                meta = json.loads(item["metadata"]) if isinstance(item["metadata"], str) else (item["metadata"] or {})
                fn = meta.get("func_name")
                if not fn:
                    return False
                runner = (LCB_IMPORTS + code + "\n\nimport json as _json, sys as _sys\n_cases = _json.loads(_sys.stdin.read())\n"
                          "_sol = Solution() if 'Solution' in globals() else None\n"
                          f"_fn = getattr(_sol, {fn!r}, globals().get({fn!r}))\nassert _fn is not None\n"
                          "for _tc in _cases:\n"
                          "    _args = [_json.loads(_l) for _l in _tc['input'].splitlines() if _l.strip()]\n"
                          "    _exp = _json.loads(_tc['output'])\n    _got = _fn(*_args)\n"
                          "    if isinstance(_got, tuple): _got = list(_got)\n"
                          "    assert _got == _exp, f'{_got!r} != {_exp!r}'\n")
                return _run(runner, json.dumps(tests), timeout_s, cwd).returncode == 0
            deadline = time.perf_counter() + timeout_s
            for tc in tests:
                rem = deadline - time.perf_counter()
                if rem <= 0.1:
                    return False
                proc = _run(LCB_IMPORTS + code + "\n", tc["input"], min(3.0, rem), cwd)
                if proc.returncode != 0 or _norm(proc.stdout) != _norm(tc["output"]):
                    return False
            return True
        except Exception:
            return False


def solve(base, model, i, item, a):
    t0 = time.time()
    body = {"model": model, "messages": [{"role": "user", "content": prompt_of(item)}], "max_tokens": a.max_tokens,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 42 + i, "reasoning_effort": a.effort}
    r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=7200).json()
    ch, u = r["choices"][0], r.get("usage") or {}
    content = ch["message"].get("content") or ""
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", u.get("reasoning_tokens")) or 0
    ok = grade(item, extract_code(content))
    return {"i": i, "question_id": item["question_id"], "difficulty": item["difficulty"], "passed": ok,
            "completion_tokens": u.get("completion_tokens"), "reasoning_tokens": rt, "finish": ch.get("finish_reason"),
            "wall_s": round(time.time() - t0, 1), "answer": content[-8000:]}  # the final answer only, for diagnosis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    model = requests.get(f"{base}/v1/models", timeout=30).json()["data"][0]["id"]
    items = select_60([json.loads(l) for l in open(a.data) if l.strip()])[: a.limit]
    done = {}
    if os.path.exists(a.out):  # resume
        done = {r["i"]: r for r in json.load(open(a.out)).get("rows", [])}
    rows = list(done.values())
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(solve, base, model, i, it, a): i for i, it in enumerate(items) if i not in done}
        for f in cf.as_completed(futs):
            row = f.result()
            rows.append(row)
            print(f"[{row['i']}] {row['difficulty']:6s} pass {int(row['passed'])} reasoning {row['reasoning_tokens']} "
                  f"completion {row['completion_tokens']} {row['finish']} {row['wall_s']} s", flush=True)
            json.dump({"tag": a.tag, "rows": sorted(rows, key=lambda r: r["i"])}, open(a.out, "w"), indent=1)
    rows.sort(key=lambda r: r["i"])
    by = {}
    for r in rows:
        by.setdefault(r["difficulty"], []).append(r["passed"])
    summary = {
        "tag": a.tag, "n": len(rows), "passed": sum(r["passed"] for r in rows),
        "by_difficulty": {d: f"{sum(v)}/{len(v)}" for d, v in sorted(by.items())},
        "reasoning_tokens_mean": statistics.mean(r["reasoning_tokens"] for r in rows),
        "reasoning_tokens_median": statistics.median(r["reasoning_tokens"] for r in rows),
        "completion_tokens_mean": statistics.mean(r["completion_tokens"] or 0 for r in rows),
        "cap_hits": sum(r["finish"] == "length" for r in rows), "wall_s": round(time.time() - t0),
    }
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
