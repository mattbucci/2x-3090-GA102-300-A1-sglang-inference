#!/usr/bin/env python3
"""Greedy outputs (with per-token logprobs) of 8 short prompts, for a paged vs unpaged compare.

python greedy8.py --port 23334 --out run.json        # collect
python greedy8.py --compare a.json b.json            # token-level compare
"""
import argparse
import json
import sys

import requests

PROMPTS = [
    "What is the capital of Australia? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Explain in two sentences why the sky is blue.",
    "List the first ten prime numbers, separated by commas.",
    "Translate to French: 'The cat sleeps on the warm windowsill.'",
    "What is 17 * 23? Show the multiplication briefly.",
    "Give three tips for writing clear commit messages.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
]


def collect(port, max_tokens):
    rows = []
    for p in PROMPTS:
        r = requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": "default",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=600,
        )
        r.raise_for_status()
        c = r.json()["choices"][0]
        toks = [(t["token"], t["logprob"]) for t in (c.get("logprobs") or {}).get("content") or []]
        msg = c["message"]
        rows.append(
            {
                "prompt": p,
                "text": (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or ""),
                "tokens": toks,
            }
        )
    return rows


def compare(a, b):
    out = []
    for x, y in zip(a, b):
        ta, tb = [t for t, _ in x["tokens"]], [t for t, _ in y["tokens"]]
        first = next((i for i, (u, v) in enumerate(zip(ta, tb)) if u != v), None)
        n = min(len(ta), len(tb)) if first is None else first
        dlp = max((abs(x["tokens"][i][1] - y["tokens"][i][1]) for i in range(n)), default=0.0)
        out.append(
            {
                "prompt": x["prompt"][:40],
                "identical_text": x["text"] == y["text"],
                "first_divergence": first,
                "tokens": [len(ta), len(tb)],
                "max_abs_logprob_diff_before_divergence": round(dlp, 5),
            }
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        a, b = (json.load(open(f)) for f in args.compare)
        res = compare(a, b)
        json.dump(res, sys.stdout, indent=1)
        print()
        print(f"identical texts: {sum(r['identical_text'] for r in res)}/{len(res)}")
    else:
        rows = collect(args.port, args.max_tokens)
        json.dump(rows, open(args.out, "w"), indent=1)
        for r in rows:
            print(repr(r["text"][:120]))
