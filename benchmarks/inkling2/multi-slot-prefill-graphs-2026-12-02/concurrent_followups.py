"""Follow-up first-token latency when several agents come back at once (issue #37).

Each of N requests owns a distinct primed prefix of about --depth tokens. A round releases N follow-ups together (a
thread barrier), each appending a unique suffix of K tokens to its own prefix and streaming one token; TTFT is taken
per request from the barrier release. --background B keeps B other requests decoding (short prompts, long outputs)
while the rounds run -- the fan-out shape, where a follow-up lands between the decode steps of the other agents.

The prompt shape is measure_extend_cost.py's single-message mode (the suffix is appended to the primed user message),
so the two instruments time the same extend. usage:
  concurrent_followups.py --port 23334 --depth 10000 --conc 4,16 --suffix-tokens 1,64 --rounds 5 --out x.json
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts", "bench"))
import measure_decode_curve as mdc  # noqa: E402
from measure_extend_cost import SUFFIX_WORDS, UNIQUE_LEADS  # noqa: E402


def suffix(k, lead_index, tag):
    chars = int(k * 4.0)
    body = f" {UNIQUE_LEADS[lead_index % len(UNIQUE_LEADS)]} [tool_result:{tag}] " + SUFFIX_WORDS * (chars // len(SUFFIX_WORDS) + 2)
    return body[:chars]


def stream_first_token(base, model, prompt, start_event=None, max_tokens=1, stop=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True}
    if start_event is not None:
        start_event.wait()
    start = time.perf_counter()
    ttft, usage = None, {}
    with requests.post(base + "/v1/chat/completions", json=body, stream=True, timeout=3600) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if stop is not None and stop.is_set():
                break
            if not line or not line.startswith(b"data: "):
                continue
            text = line[6:].decode()
            if text.strip() == "[DONE]":
                break
            event = json.loads(text)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if ttft is None and (delta.get("reasoning_content") or delta.get("content") or choice.get("finish_reason")):
                    ttft = time.perf_counter() - start
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return ttft, usage.get("prompt_tokens"), cached


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--depth", type=int, default=10000)
    ap.add_argument("--conc", default="4,16")
    ap.add_argument("--suffix-tokens", default="1,64")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--background", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    model = requests.get(base + "/v1/models", timeout=60).json()["data"][0]["id"]
    ks = [int(x) for x in args.suffix_tokens.split(",")]
    cells = []
    stop = threading.Event()
    background = []
    if args.background:
        for b in range(args.background):
            t = threading.Thread(target=stream_first_token, daemon=True, kwargs=dict(
                base=base, model=model, prompt=f"Write a very long, detailed essay about topic number {b}: operating systems.",
                max_tokens=20000, stop=stop))
            t.start()
            background.append(t)
        time.sleep(8)  # every background request is past its prefill and decoding
    for n in [int(x) for x in args.conc.split(",")]:
        body = mdc.build_prompt(args.depth)
        prefixes = [f"Document {i:02d} of the archive.\n" + body for i in range(n)]
        for i, p in enumerate(prefixes):  # prime, one at a time, not measured
            _, pt, _ = stream_first_token(base, model, p)
        print(f"conc {n}: primed {n} prefixes of {pt} tokens", flush=True)
        for ki, k in enumerate(ks):
            rows = []
            for r in range(args.rounds):
                go = threading.Event()
                out = [None] * n

                def worker(i):
                    out[i] = stream_first_token(base, model, prefixes[i] + suffix(k, ki * 8 + r, f"c{n}-k{k}-r{r}-i{i}"), go)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
                for t in threads:
                    t.start()
                time.sleep(0.5)
                go.set()
                for t in threads:
                    t.join()
                rows.append(out)
            ttfts = [x[0] * 1000 for row in rows for x in row if x and x[0] is not None]
            new = [x[1] - x[2] for row in rows for x in row if x and x[1] is not None and x[2] is not None]
            cell = {"depth": args.depth, "concurrent": n, "background": args.background, "suffix_tokens": k,
                    "rounds": args.rounds, "requests": len(ttfts),
                    "ttft_ms_p50": round(statistics.median(ttfts), 1), "ttft_ms_p90": round(pct(ttfts, 0.9), 1),
                    "ttft_ms_mean": round(statistics.fmean(ttfts), 1), "ttft_ms_max": round(max(ttfts), 1),
                    "round_last_ms": [round(max(x[0] for x in row) * 1000, 1) for row in rows],
                    "new_tokens_min": min(new) if new else None, "new_tokens_max": max(new) if new else None,
                    "cache_hit_verified": len(new) == len(ttfts) and all(x[2] and x[2] > 0 for row in rows for x in row),
                    "ttft_ms": [[round(x[0] * 1000, 1) for x in row] for row in rows]}
            cells.append(cell)
            print(f"  conc {n} bg {args.background} +{k} tok: p50 {cell['ttft_ms_p50']} p90 {cell['ttft_ms_p90']} max {cell['ttft_ms_max']} ms; "
                  f"last of round {cell['round_last_ms']}; new tokens {cell['new_tokens_min']}..{cell['new_tokens_max']}", flush=True)
    stop.set()
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"label": args.label, "method": __doc__.split("\n\n")[1], "cells": cells}, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
