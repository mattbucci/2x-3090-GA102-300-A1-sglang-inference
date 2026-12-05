#!/usr/bin/env python3
"""Thinking length at fixed accuracy: GSM8K test problems through the served chat endpoint, recording the server's
reasoning-token and answer-token counts and the final-answer match per problem.

Built to compare a looped preset with its stock arm (R9700's looped Qwen3.8: about half the thinking at the same
SWE-bench resolve rate). Same problems, same sampling seed per problem, the model's own sampling defaults.

  probe_thinking_length.py --port 23334 --tag qwen4-t3 --parquet <gsm8k test parquet> --n 40 --out think.json
"""
import argparse
import json
import re
import statistics

import pyarrow.parquet as pq
import requests

PROMPT = "{q}\n\nSolve the problem. End your reply with a line of the form 'Answer: <number>'."


def gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def pred(text: str):
    m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", text or "")
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(a, b) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    model = requests.get(f"{base}/v1/models", timeout=30).json()["data"][0]["id"]
    rows = []
    for i, ex in enumerate(pq.read_table(a.parquet).to_pylist()[: a.n]):
        r = requests.post(f"{base}/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": PROMPT.format(q=ex["question"])}],
            "max_tokens": a.max_tokens,
            "seed": 1000 + i,
        }, timeout=3600).json()
        ch, u = r["choices"][0], r.get("usage") or {}
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", u.get("reasoning_tokens")) or 0
        ok = same(pred(ch["message"].get("content")), gold(ex["answer"]))
        rows.append({"i": i, "correct": ok, "reasoning_tokens": rt, "completion_tokens": u.get("completion_tokens"),
                     "finish": ch.get("finish_reason")})
        print(f"[{i}] correct {int(ok)} reasoning {rt} completion {u.get('completion_tokens')} {ch.get('finish_reason')}",
              flush=True)
    rt = [r["reasoning_tokens"] for r in rows]
    summary = {
        "tag": a.tag, "n": len(rows), "correct": sum(r["correct"] for r in rows),
        "reasoning_tokens_mean": statistics.mean(rt), "reasoning_tokens_median": statistics.median(rt),
        "completion_tokens_mean": statistics.mean(r["completion_tokens"] or 0 for r in rows),
        "truncated": sum(r["finish"] == "length" for r in rows),
    }
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
