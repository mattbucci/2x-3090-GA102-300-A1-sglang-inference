#!/usr/bin/env python3
"""Acceptance sample at depth: one long natural-text passage per depth, prefilled once (cold, cache flushed), then
8 different questions on it (each a cache hit on the passage, 256 greedy tokens, thinking off, ignore_eos).
usage: accept_probe.py <port> <out.json>.  Accepted tokens per cycle come from the server log (one group of
'Decode batch' lines per question); tok/s here is streamed (t_end - t_first) / (n - 1) as in bench_long_context."""
import json
import os
import sys
import time

import requests

port, out = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
base = f"http://127.0.0.1:{port}"
hay = open(os.path.join(here, "..", "..", "quality", "haystack-platypus.txt")).read()
QUESTIONS = [
    "Summarize the passage above in one paragraph.",
    "List the five most important facts stated in the passage above, one per line.",
    "Write three exam questions about the passage above, each with its answer.",
    "Which part of the passage above would a student find hardest, and why? Answer in detail.",
    "Rewrite the first topic of the passage above as a short dialogue between a teacher and a student.",
    "Explain the last topic discussed in the passage above to a ten-year-old.",
    "Write a Python function, with a docstring, that solves one of the problems posed in the passage above.",
    "Translate the opening of the passage above into French, then comment on the translation.",
]
DEPTHS = {"131K": 416000, "250K": 787000}  # characters of passage (131,0xx and 249,9xx tokens with this tokenizer)
model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
rows = []
for name, chars in DEPTHS.items():
    text = hay
    while len(text) < chars:
        text += "\n\n" + hay
    passage = text[:chars]
    assert requests.post(base + "/flush_cache", timeout=30).status_code == 200
    for qi, q in enumerate(QUESTIONS):
        body = {"model": model, "messages": [{"role": "user", "content": passage + "\n\n" + q}], "max_tokens": 256,
                "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter(); t_first = None; usage = None; txt = ""
        with requests.post(base + "/v1/chat/completions", json=body, stream=True, timeout=3600) as r:
            assert r.status_code == 200, r.text[:300]
            for line in r.iter_lines():
                if not line or not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                j = json.loads(line[5:].strip())
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                    if piece and t_first is None:
                        t_first = time.perf_counter()
                    txt += piece
        t_end = time.perf_counter()
        n = usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        rows.append({"depth": name, "q": qi, "prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached,
                     "completion_tokens": n, "ttft_ms": round((t_first - t0) * 1000, 1),
                     "tok_per_sec": round((n - 1) / (t_end - t_first), 2), "text": txt})
        print(name, qi, usage["prompt_tokens"], "cached", cached, rows[-1]["ttft_ms"], rows[-1]["tok_per_sec"], flush=True)
        json.dump(rows, open(out, "w"), indent=1)
