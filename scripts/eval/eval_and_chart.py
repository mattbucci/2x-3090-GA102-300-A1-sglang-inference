#!/usr/bin/env python3
"""Run quality evals across models and generate comparison charts.

Benchmarks: MMLU, HumanEval, LAB-Bench (7 science benchmarks), Needle-in-Haystack
Generates PNG bar charts for the README. Supports resume — cached results are skipped.

Usage:
    # Run evals (start each model server on port 23334 before running):
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "REAM-30B"
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "Coder-30B"
    python scripts/eval/eval_and_chart.py --run --port 23334 --tag "REAP-28B"

    # Generate charts from saved results:
    python scripts/eval/eval_and_chart.py --chart

LAB-Bench benchmarks (text-only, futurehouse/lab-bench):
    LitQA2, DbQA, SuppQA, TableQA, ProtocolQA, SeqQA, CloningScenarios
    (FigQA excluded — requires image input)
"""
import argparse
import json
import os
import re
import subprocess
import zlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from datasets import load_dataset

RESULTS_DIR = Path("benchmarks/quality")


def _answer_text(msg):
    """Combine content + reasoning_content. With a `--reasoning-parser` active,
    a model that emits its answer inside the thinking stream (or never closes
    </think>) puts everything in reasoning_content and leaves content empty —
    so an MC answer letter must be looked for in BOTH fields, else the whole
    reasoning-parser fleet scores ~0 (observed on qwen3-ream)."""
    c = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    # reasoning FIRST so the FINAL answer (in content) is the LAST letter the
    # `matches[-1]` extraction picks; falls back to reasoning when content empty.
    return (rc + "\n" + c) if rc else c


def get_max_tokens(base_url, default=4096):
    """Query model server for max context length."""
    try:
        r = requests.get(base_url.replace("/chat/completions", "/models"), timeout=5).json()
        return r["data"][0].get("max_model_len", default)
    except Exception:
        return default


def thinking_format_eval(url, max_tokens=1024):
    """Test whether the model produces proper <think> tags and stops cleanly."""
    prompts = [
        ("simple_mc", "What is 2+2?\nA. 3\nB. 4\nC. 5\nD. 6\n\nAnswer with just the letter:"),
        ("reasoning", "If all roses are flowers and some flowers fade quickly, can we conclude all roses fade quickly?\nA. Yes\nB. No\nC. Cannot determine\nD. Only some\n\nAnswer with just the letter:"),
        ("knowledge", "What is the capital of Japan?\nA. Beijing\nB. Seoul\nC. Tokyo\nD. Bangkok\n\nAnswer with just the letter:"),
        ("code", "What does `len([1,2,3])` return in Python?\nA. 2\nB. 3\nC. 4\nD. Error\n\nAnswer with just the letter:"),
        ("hard_mc", "In quantum mechanics, the commutator [x, p] equals:\nA. 0\nB. ih\nC. -ih\nD. h\n\nAnswer with just the letter:"),
    ]
    results = []
    for name, prompt in prompts:
        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": max_tokens, "temperature": 0}, timeout=120).json()
            content = _answer_text(r["choices"][0]["message"])
            comp_tokens = r["usage"]["completion_tokens"]
            finish = r["choices"][0]["finish_reason"]
            has_think_open = "<think>" in content
            has_think_close = "</think>" in content
            has_tags = has_think_open and has_think_close
            # Check for answer after think block
            after_think = content.split("</think>")[-1].strip() if has_think_close else content
            answer_matches = re.findall(r"\b[ABCD]\b", after_think)
            clean_answer = len(answer_matches) > 0
            results.append({
                "name": name, "tokens": comp_tokens, "finish": finish,
                "has_think_tags": has_tags, "clean_answer": clean_answer,
                "truncated": finish == "length",
            })
        except Exception as e:
            results.append({"name": name, "error": str(e)[:100]})

    tagged = sum(1 for r in results if r.get("has_think_tags", False))
    clean = sum(1 for r in results if r.get("clean_answer", False))
    truncated = sum(1 for r in results if r.get("truncated", False))
    total = len(results)
    return {
        "results": results,
        "think_tags_rate": tagged / total if total else 0,
        "clean_answer_rate": clean / total if total else 0,
        "truncation_rate": truncated / total if total else 0,
        "avg_tokens": sum(r.get("tokens", 0) for r in results) / total if total else 0,
    }


def mmlu_eval(url, n_samples=200, max_workers=8, max_tokens=4096):
    """MMLU multiple-choice reasoning."""
    ds = load_dataset("cais/mmlu", "all", split="test")
    # sorted: set() order follows the per-process hash seed, so a sub-57-sample run used to draw a different
    # subject subset every process (29/30 vs 23/30 on the same server, 2026-11-01). Full-57 runs cover every subject.
    subjects = sorted(set(ds["subject"]))
    per_subject = max(1, n_samples // len(subjects))
    samples = []
    for subj in subjects:
        samples.extend([x for x in ds if x["subject"] == subj][:per_subject])
    samples = samples[:n_samples]
    choices_map = ["A", "B", "C", "D"]
    correct = total = 0
    items = {}  # per question, so two runs can be paired

    def eval_one(item):
        q, choices, answer_idx = item["question"], item["choices"], item["answer"]
        prompt = f"Question: {q}\n"
        for i, c in enumerate(choices):
            prompt += f"{choices_map[i]}. {c}\n"
        prompt += "\nAnswer with just the letter (A, B, C, or D):"
        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": max_tokens, "temperature": 0}, timeout=300).json()
            content = _answer_text(r["choices"][0]["message"])
            # Strip thinking tags and free-form reasoning preambles
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[ABCD]\b", content)
            return (matches[-1] if matches else "") == choices_map[answer_idx]
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(eval_one, s): f"{s['subject']}:{zlib.crc32((s['question'] + str(s['choices'])).encode()):08x}" for s in samples}
        for f in as_completed(futs):
            total += 1; correct += f.result(); items[futs[f]] = int(f.result())
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0, "items": items}


def _he_exec_check(full_code, test_code, entry, timeout=10):
    """Run a HumanEval solution + its test in an ISOLATED SUBPROCESS with a hard
    timeout. A pathological / infinite generation (e.g. a bad O(2^n) prime_fib
    genexpr) otherwise hangs the eval forever — one spun 4 h GIL-bound and stalled
    the whole fleet refresh (2026-06-08). signal.alarm can't help: exec runs in a
    ThreadPoolExecutor worker, not the main thread. Subprocess + timeout is the
    only robust kill. Returns True only if the test passes within `timeout`s."""
    script = f"{full_code}\n{test_code}\ncheck({entry})\n"
    try:
        p = subprocess.run([sys.executable, "-c", script],
                           capture_output=True, timeout=timeout)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False


def humaneval_eval(url, n_samples=30, max_workers=4, max_tokens=4096):
    """HumanEval pass@1 via the CHAT endpoint.

    The raw /completions endpoint zeros chat/instruct models whose chat template
    wraps the prompt (Gemma read 0% — an artifact, not a capability loss). Ask via
    chat for the full function in a code block; extraction is robust to thinking and
    to the model returning either the whole function (redefines entry_point -> use
    whole) or just a body (-> prepend the prompt). Takes the LAST code block so a
    thinking model's scratch code blocks don't shadow the final answer.
    """
    ds = list(load_dataset("openai/openai_humaneval", split="test"))[:n_samples]
    passed = total = 0
    items = {}

    def eval_one(item):
        prompt, test, entry = item["prompt"], item["test"], item["entry_point"]
        try:
            r = requests.post(url, json={"model": "default", "messages": [{"role": "user",
                "content": ("Complete this Python function. Reply with ONLY the full function "
                            "(signature + body) in a single ```python code block.\n\n```python\n"
                            + prompt + "\n```")}],
                # No-think for code: thinking models otherwise spend the budget on CoT and
                # truncate before emitting the function (qwen36 80%->13% on chat-HE). Disabling
                # thinking lets them complete code directly; no-op for non-thinking models.
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": min(max_tokens, 4096), "temperature": 0}, timeout=600).json()
            content = _answer_text(r["choices"][0]["message"])
            blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
            code = blocks[-1] if blocks else content
            full = code if re.search(rf"def\s+{re.escape(entry)}\b", code) else prompt + code
            # A model that re-emits the function without the prompt's `from typing import
            # List` lines failed every typed task on a NameError (Inkling-2-Mini 17/30 ->
            # 29/30 with them, 2026-11-22). Prepending the prompt's imports cannot fail a
            # correct answer, so the score now measures the code, not the import echo.
            imports = "\n".join(l for l in prompt.splitlines()
                                 if re.match(r"\s*(from\s+\S+\s+import|import)\s", l))
            return _he_exec_check(imports + "\n" + full, test, entry, timeout=10)
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(eval_one, s): s["task_id"] for s in ds}
        for f in as_completed(futs):
            total += 1; passed += f.result(); items[futs[f]] = int(f.result())
    return {"passed": passed, "total": total, "pass_rate": passed / total if total else 0, "items": items}


LAB_BENCH_BENCHMARKS = ["LitQA2", "DbQA", "SuppQA", "TableQA", "ProtocolQA", "SeqQA", "CloningScenarios"]
# FigQA excluded — requires image input (VL models only)


def labbench_eval(url, bench_name, n_samples=50, max_workers=1, max_tokens=4096):
    """Run a single LAB-Bench text-only benchmark."""
    import random, string
    ds = list(load_dataset("futurehouse/lab-bench", name=bench_name, split="train"))
    if n_samples and n_samples < len(ds):
        random.seed(42)
        ds = random.sample(ds, n_samples)
    correct = total = 0

    def eval_one(item):
        q = item["question"]
        ideal = item["ideal"]
        distractors = item.get("distractors") or []
        if not distractors:
            return None  # skip items with no options
        options = [ideal] + distractors
        random.seed(zlib.crc32(q.encode()))  # hash() is per process: every run drew other option orders
        random.shuffle(options)
        choices_map = list(string.ascii_uppercase[:len(options)])
        correct_letter = choices_map[options.index(ideal)]

        prompt = f"Question: {q}\n\nOptions:\n"
        for i, opt in enumerate(options):
            prompt += f"{choices_map[i]}. {opt}\n"
        prompt += "\nAnswer with just the letter:"

        try:
            r = requests.post(url, json={"model": "default", "messages": [
                {"role": "user", "content": prompt}
            ], "max_tokens": max_tokens, "temperature": 0}, timeout=300).json()
            content = _answer_text(r["choices"][0]["message"])
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            matches = re.findall(r"\b[A-Z]\b", content)
            return (matches[-1] if matches else "") == correct_letter
        except Exception:
            return False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(eval_one, s) for s in ds]):
            result = f.result()
            if result is not None:
                total += 1; correct += result
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0}


def labbench_suite(url, n_samples=50, max_workers=1, max_tokens=4096):
    """Run all text-only LAB-Bench benchmarks."""
    results = {}
    for bench in LAB_BENCH_BENCHMARKS:
        print(f"    {bench}...", end=" ", flush=True)
        r = labbench_eval(url, bench, n_samples=n_samples, max_workers=max_workers, max_tokens=max_tokens)
        results[bench] = r
        print(f"{r['accuracy']:.1%} ({r['correct']}/{r['total']})")
    # Overall average
    total_correct = sum(r["correct"] for r in results.values())
    total_n = sum(r["total"] for r in results.values())
    results["_overall"] = {"correct": total_correct, "total": total_n, "accuracy": total_correct / total_n if total_n else 0}
    return results


def needle_eval(url, lengths=[1024, 4096, 16384, 65536], depths=(0.1, 0.5, 0.9), max_tokens=4096,
                budget=None, temperature=0, haystack=None, chars_per_token=4.5, flush=False, preamble=""):
    """Needle-in-a-haystack at various context lengths AND depths.

    Varying the needle DEPTH (fraction through the filler) catches lost-in-the-
    middle — a model can ace start/end placement yet miss the middle at long
    context, which a single mid-placement test hides. score = found-rate across
    all (ctx, depth) cells. Set depths=(0.5,) for the cheaper single-placement test.

    `haystack` replaces the repeated-sentence filler with natural text (a corpus
    string, tiled to length) — the repetitive filler is a repetition attractor
    for some checkpoints (Qwen3.6 quotes it at T=0; Flint's NoPE full-attention
    layers see every filler key as near-identical), so a miss on it is not yet a
    retrieval verdict. `chars_per_token` must match the haystack under the served
    tokenizer (filler 4.5; English prose ~3.4 on Flint). `flush` POSTs
    /flush_cache before each cell so no prefix comes from the radix cache.
    """
    filler = haystack or "The quick brown fox jumps over the lazy dog. " * 100
    needle = "The secret password is: BANANA42."
    # Needle answers are short — cap at 512 regardless of model context.
    # `budget` overrides the cap (band probes replaying a missed cell with a
    # larger budget to tell a thinking-length wobble from a retrieval miss).
    needle_budget = budget if budget else min(max_tokens, 512)
    # temperature=None omits the field, so the server applies the checkpoint's
    # generation_config defaults — what the agentic scaffolds get (they send no
    # sampling params). Tells a greedy knife-edge from a sampled-decoding miss.
    sampling = {} if temperature is None else {"temperature": temperature}
    results = []
    for ctx in lengths:
        # 4.5 chars/token measured for this filler across Qwen/Gemma/Mistral
        # tokenizers (2026-07-14 audit: the old 4.0 assumption under-filled all
        # labels to 89% — "250K" cells were ~222K actual). usage.prompt_tokens
        # is recorded per cell below as the server-verified depth. A natural
        # haystack tokenizes differently per model: when the server rejects the
        # prompt as longer than its window it names the true count, so the cell
        # rescales chars/token from that and retries (the rescaled value carries
        # to the later cells) instead of logging a silent miss (Flint 250K on
        # 2026-10-31: three "misses" that were three 400s).
        for depth in depths:
            err = None
            for _attempt in range(4):
                n_chars = int(ctx * chars_per_token)
                body = (filler * (n_chars // len(filler) + 1))[:n_chars]
                pos = int(len(body) * depth)
                # `preamble` states the task before the haystack as well (deep-context framing A/B)
                prompt = (preamble + body[:pos] + "\n" + needle + "\n" + body[pos:]
                          + "\n\nWhat is the secret password? Answer with just the password.")
                try:
                    if flush:
                        requests.post(url.rsplit("/v1/", 1)[0] + "/flush_cache", timeout=60)
                    r = requests.post(url, json={"model": "default", "messages": [
                        {"role": "user", "content": prompt}
                    ], "max_tokens": needle_budget, **sampling}, timeout=max(600, ctx // 150)).json()
                except Exception as e:
                    r = {"error": {"message": f"request failed: {e}"}}
                if "choices" in r:
                    err = None
                    break
                err = str((r.get("error") or {}).get("message", r.get("error", r)))[:300] if isinstance(r, dict) else str(r)[:300]
                # server wordings: "The input (N tokens) is longer than the model's context length (L tokens)",
                # "Requested token count exceeds the model's maximum context length of L tokens. You requested
                # a total of T tokens: N tokens from the input messages and B tokens for the completion.", and
                # upstream main (2026-11): "Input length (N tokens) exceeds the maximum allowed length (M tokens).
                # This model's maximum context length is M tokens on this server."
                m = (re.search(r"[Ii]nput (?:length )?\((\d+) tokens\)", err)
                     or re.search(r"(\d+) tokens from the input", err))
                lim = (re.search(r"context length(?: of| is)? \(?(\d+) tokens", err)
                       or re.search(r"maximum allowed length \((\d+) tokens\)", err))
                if not m:
                    break
                target = ctx
                if lim:   # the prompt must leave room for the answer budget inside the window
                    target = min(ctx, int(lim.group(1)) - needle_budget - 256)
                chars_per_token = chars_per_token * target / int(m.group(1)) * 0.995
            try:
                if err:
                    raise RuntimeError(err)
                msg = r["choices"][0]["message"]
                found = "BANANA42" in (_answer_text(msg) or "")
                actual = r.get("usage", {}).get("prompt_tokens")
                # Record WHY a cell missed: a thinking model that burns the
                # budget before answering (finish=length, needle absent from
                # the reasoning) is a thinking-length wobble, not a retrieval
                # failure — the v0.5.22 flip could not tell the two apart.
                finish = r["choices"][0].get("finish_reason")
                excerpt = ((msg.get("content") or "")[-160:], (msg.get("reasoning_content") or "")[-160:])
                comp_tok = r.get("usage", {}).get("completion_tokens")
                # A miss keeps the whole answer + reasoning: a 1-token content
                # with finish=stop (seen on Flint at 243K under sampling) is
                # unreadable from a 160-char tail.
                miss = None if found else {"content": msg.get("content"), "reasoning": msg.get("reasoning_content")}
            except Exception as e:
                found = False
                actual = finish = comp_tok = None
                excerpt = ("", "")
                miss = None
                err = err or str(e)[:200]
            results.append({"context": ctx, "depth": depth, "found": found,
                            "actual_prompt_tokens": actual, "finish_reason": finish,
                            "haystack": "natural" if haystack else "filler", "flushed": bool(flush),
                            "completion_tokens": comp_tok,
                            "content_tail": excerpt[0], "reasoning_tail": excerpt[1],
                            **({"miss": miss} if miss else {}),
                            **({"error": err} if err else {})})
    return {"results": results, "score": sum(r["found"] for r in results) / len(results) if results else 0}


def run_eval(port, tag, mmlu_n=200, he_n=30, labbench_n=50, needle_lengths=[1024, 4096, 16384, 65536], workers=1, mc_budget_arg=0):
    """Run all benchmarks and save results."""
    url = f"http://localhost:{port}/v1/chat/completions"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    max_ctx = get_max_tokens(url)
    # MC reasoning budget. Default 1024 suits no-<think> models. THINKING models need
    # enough budget to CLOSE </think> and emit the letter — at 1024 a hard question
    # truncates mid-think (finish=length, no post-think answer) and scores wrong, which
    # is the quant-overthinking artifact, NOT a knowledge gap (see arXiv 2606.00206).
    # Pass --mc-budget for thinking models (e.g. 2560); the truncation_rate in the
    # thinking-format check tells you whether even that was enough.
    mc_budget = min(mc_budget_arg, max_ctx - 512) if mc_budget_arg else min(1024, max_ctx - 512)
    print(f"{'=' * 50}")
    print(f"Quality Eval: {tag} (workers={workers}, max_context={max_ctx})")
    print(f"{'=' * 50}")

    outfile = RESULTS_DIR / f"{tag.replace(' ', '_')}.json"
    # Resume from partial results if available
    if outfile.exists():
        results = json.load(open(outfile))
        results["timestamp"] = time.strftime("%Y-%m-%d %H:%M")
    else:
        results = {"tag": tag, "timestamp": time.strftime("%Y-%m-%d %H:%M"), "max_context": max_ctx}

    def save():
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)

    # Thinking format check — run first, fast diagnostic
    if "thinking" not in results:
        print(f"\nThinking format check...")
        results["thinking"] = thinking_format_eval(url, max_tokens=mc_budget)
        tf = results["thinking"]
        tags_pct = tf["think_tags_rate"] * 100
        clean_pct = tf["clean_answer_rate"] * 100
        trunc_pct = tf["truncation_rate"] * 100
        print(f"  <think> tags: {tags_pct:.0f}%  clean answers: {clean_pct:.0f}%  truncated: {trunc_pct:.0f}%  avg tokens: {tf['avg_tokens']:.0f}")
        if tags_pct == 0:
            print(f"  WARNING: model not producing <think> tags — thinking format may be broken")
        save()
    else:
        tf = results["thinking"]
        print(f"\nThinking: tags={tf['think_tags_rate']:.0%} clean={tf['clean_answer_rate']:.0%} (cached)")

    if "mmlu" not in results or results["mmlu"].get("total", 0) == 0:
        print(f"\nMMLU ({mmlu_n} samples)...")
        results["mmlu"] = mmlu_eval(url, mmlu_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  {results['mmlu']['accuracy']:.1%}")
        save()
    else:
        print(f"\nMMLU: {results['mmlu']['accuracy']:.1%} (cached)")

    if "humaneval" not in results or results["humaneval"].get("total", 0) == 0:
        print(f"\nHumanEval ({he_n} samples)...")
        results["humaneval"] = humaneval_eval(url, he_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  {results['humaneval']['pass_rate']:.1%}")
        save()
    else:
        print(f"\nHumanEval: {results['humaneval']['pass_rate']:.1%} (cached)")

    if labbench_n <= 0:
        # --labbench-samples 0 skips LAB-Bench (it used to mean "all 199 LitQA2 items" — an
        # A/B that only wants MMLU + HumanEval burned an hour per arm on 2026-10-31).
        print("\nLAB-Bench: skipped (--labbench-samples 0)")
    elif "labbench" not in results or not results["labbench"].get("_overall"):
        print(f"\nLAB-Bench ({labbench_n} samples per benchmark, {len(LAB_BENCH_BENCHMARKS)} benchmarks)...")
        results["labbench"] = labbench_suite(url, n_samples=labbench_n, max_workers=workers, max_tokens=mc_budget)
        print(f"  Overall: {results['labbench']['_overall']['accuracy']:.1%}")
        save()
    else:
        lb = results["labbench"]
        print(f"\nLAB-Bench: {lb['_overall']['accuracy']:.1%} (cached)")
        for bench in LAB_BENCH_BENCHMARKS:
            if bench in lb:
                print(f"    {bench}: {lb[bench]['accuracy']:.1%}")

    needle_lengths = [l for l in needle_lengths if l > 0]
    if not needle_lengths:
        print("\nNeedle: skipped (--needle-lengths 0)")
    elif "needle" not in results or not results["needle"].get("results"):
        print(f"\nNeedle ({needle_lengths})...")
        results["needle"] = needle_eval(url, needle_lengths, max_tokens=mc_budget)
        for r in results["needle"]["results"]:
            print(f"  {r['context']:>7d} @{r.get('depth', 0.5):.0%}: {'✓' if r['found'] else '✗'}")
        print(f"  needle score: {results['needle']['score']:.1%}")
        save()
    else:
        print(f"\nNeedle: {results['needle']['score']:.1%} (cached)")

    print(f"\nSaved to {outfile}")
    return results


def generate_charts(chart_all=False):
    """Generate PNG comparison charts from saved results."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("pip install matplotlib for charts")
        return

    # Load only real quality receipts. benchmarks/quality/ also holds bakeoff-*.json
    # (key "preset"), tooluse256k-*.json (has "tag" but no quality metric), audit +
    # context-reliability jsons — a bare r["tag"] over all of them crashed this chart.
    results = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if "tag" in d and any(k in d for k in ("mmlu", "humaneval", "labbench", "needle")):
            results.append(d)

    if not results:
        print("No quality results found. Run evals first.")
        return

    # README chart = the CURRENT fleet: one bar per preset, its latest COMPLETE
    # receipt on a versioned stack tag (<preset>-vNNNN, >= v0514 — the current
    # naming era). Partial re-runs (-needle2 / -mmlu2 / -needle-deep) and
    # in-progress receipts (a section still missing) never displace a complete
    # one; legacy unversioned experiment tags are left to --chart-all.
    if not chart_all:
        import re
        latest = {}
        for r in results:
            m = re.fullmatch(r"(.+)-v(\d{4})", r["tag"])
            if not m or int(m.group(2)) < 514:
                continue
            if not all(k in r for k in ("mmlu", "humaneval", "labbench", "needle", "thinking")):
                continue
            preset, ver = m.group(1), int(m.group(2))
            if preset not in latest or ver > latest[preset][0]:
                latest[preset] = (ver, r)
        results = [v[1] for _, v in sorted(latest.items())]
        if not results:
            print("No complete versioned receipts found; use --chart-all.")
            return
        print(f"Charting {len(results)} presets (latest complete receipt each): "
              + ", ".join(r["tag"] for r in results))

    tags = [r["tag"] for r in results]

    def get_score(r, path, key):
        """Get score, return None if benchmark wasn't run (total=0)."""
        d = r
        for p in path:
            d = d.get(p, {})
        if not d:
            return None
        if isinstance(d, dict) and d.get("total", 0) == 0 and key in ("accuracy", "pass_rate"):
            return None
        return d.get(key)

    mmlu = [get_score(r, ["mmlu"], "accuracy") for r in results]
    he = [get_score(r, ["humaneval"], "pass_rate") for r in results]
    labbench = [get_score(r, ["labbench", "_overall"], "accuracy") for r in results]
    needle = [get_score(r, ["needle"], "score") for r in results]
    # clean_answer_rate is the thinking metric that survives the reasoning
    # parser (think_tags_rate is 0 whenever the server strips <think> blocks).
    think_tags = [get_score(r, ["thinking"], "clean_answer_rate") for r in results]

    benchmarks = [
        ("MMLU (%)", mmlu),
        ("HumanEval pass@1 (%)", he),
        ("LAB-Bench (%)", labbench),
        ("Needle-in-Haystack (%)", needle),
        ("Thinking: clean answer (%)", think_tags),
    ]
    # Only show benchmarks that have at least one result
    benchmarks = [(t, d) for t, d in benchmarks if any(v is not None for v in d)]
    n_bench = len(benchmarks)

    fig, axes = plt.subplots(1, n_bench, figsize=(4.5 * n_bench, 5))
    if n_bench == 1:
        axes = [axes]
    fig.suptitle("Quality Comparison (INT4 AWQ, 2x RTX 3090)", fontsize=14, fontweight="bold")

    _palette = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#00BCD4", "#8BC34A", "#FFC107", "#E91E63", "#3F51B5"]
    colors = [_palette[i % len(_palette)] for i in range(len(tags))]

    for ax, (title, data) in zip(axes, benchmarks):
        vals = [v * 100 if v is not None else 0 for v in data]
        tested = [v is not None for v in data]
        bar_colors = [colors[i] if tested[i] else "#E0E0E0" for i in range(len(tags))]
        bars = ax.bar(range(len(tags)), vals, color=bar_colors)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 110)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, (bar, val) in enumerate(zip(bars, vals)):
            if tested[i]:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 2,
                        "N/A", ha="center", va="bottom", fontsize=9, color="#999")

    plt.tight_layout()
    outpath = RESULTS_DIR / "quality_comparison.png"
    plt.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"Chart saved to {outpath}")

    # Print summary table
    print(f"\n{'Model':<20} {'MMLU':>8} {'HumanEval':>10} {'LAB-Bench':>10} {'Needle':>8} {'<think>':>8}")
    print("-" * 68)
    for i, r in enumerate(results):
        m = f"{mmlu[i]*100:.1f}%" if mmlu[i] is not None else "N/A"
        h = f"{he[i]*100:.1f}%" if he[i] is not None else "N/A"
        l = f"{labbench[i]*100:.1f}%" if labbench[i] is not None else "N/A"
        n = f"{needle[i]*100:.1f}%" if needle[i] is not None else "N/A"
        t = f"{think_tags[i]*100:.0f}%" if think_tags[i] is not None else "N/A"
        print(f"{tags[i]:<20} {m:>8} {h:>10} {l:>10} {n:>8} {t:>8}")

    # Print LAB-Bench breakdown if available
    has_lb = any(r.get("labbench") for r in results)
    if has_lb:
        print(f"\nLAB-Bench breakdown:")
        header = f"  {'Benchmark':<20}" + "".join(f"{t:>12}" for t in tags)
        print(header)
        print("  " + "-" * (20 + 12 * len(tags)))
        for bench in LAB_BENCH_BENCHMARKS:
            row = f"  {bench:<20}"
            for r in results:
                lb = r.get("labbench", {}).get(bench, {})
                if lb and lb.get("total", 0) > 0:
                    row += f"{lb['accuracy']*100:>11.1f}%"
                else:
                    row += f"{'N/A':>12}"
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run evals")
    parser.add_argument("--chart", action="store_true", help="Generate charts")
    parser.add_argument("--chart-all", action="store_true", help="Chart every receipt (all stacks/tags), not just the latest per preset")
    parser.add_argument("--port", type=int, default=23334)
    parser.add_argument("--tag", type=str, default="model")
    parser.add_argument("--mmlu-samples", type=int, default=200)
    parser.add_argument("--humaneval-samples", type=int, default=30)
    parser.add_argument("--labbench-samples", type=int, default=50, help="Samples per LAB-Bench benchmark")
    parser.add_argument("--needle-lengths", type=str, default="1024,4096,16384,65536")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent requests (1 for single-user models)")
    parser.add_argument("--mc-budget", type=int, default=0,
                        help="Max tokens for MMLU/HumanEval/LAB-Bench answers (0=auto 1024; thinking models want ~2560)")
    args = parser.parse_args()

    if args.run:
        lengths = [int(x) for x in args.needle_lengths.split(",")]
        run_eval(args.port, args.tag, args.mmlu_samples, args.humaneval_samples, args.labbench_samples, lengths, args.workers, args.mc_budget)

    if args.chart:
        generate_charts(chart_all=args.chart_all)

    if not args.run and not args.chart:
        parser.print_help()
