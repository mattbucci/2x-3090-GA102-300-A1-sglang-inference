#!/usr/bin/env python3
"""Greedy outputs of fixed prompts, cache flushed first. usage: parity_probe.py <port> <short|mid> <out.json>
short: the 8 prompts of short-prompts.json (HumanEval, 60-250 tokens), max_tokens 200.
mid:   8 slices of 30,000 chars of benchmarks/quality/haystack-platypus.txt (about 8K tokens) + a summary ask, max_tokens 160."""
import json
import os
import sys
import urllib.request

port, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
base = f"http://127.0.0.1:{port}"


def post(path, body=None):
    req = urllib.request.Request(base + path, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=1800).read()


model = json.loads(urllib.request.urlopen(base + "/v1/models", timeout=30).read())["data"][0]["id"]
if mode == "short":
    prompts, max_tokens = json.load(open(os.path.join(here, "short-prompts.json"))), 200
else:
    hay = open(os.path.join(here, "..", "..", "quality", "haystack-platypus.txt")).read()
    prompts = [hay[i * 50000 : i * 50000 + 30000] + "\n\nSummarize the passage above in one paragraph." for i in range(8)]
    max_tokens = 160
post("/flush_cache")
rows = []
for p in prompts:
    d = json.loads(post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": p}], "temperature": 0,
                                                 "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}))
    m = d["choices"][0]["message"]
    rows.append({"prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"],
                 "text": (m.get("reasoning_content") or "") + (m.get("content") or "")})
json.dump(rows, open(out, "w"), indent=1)
print(mode, "prompt tokens", [r["prompt_tokens"] for r in rows], "completion tokens", [r["completion_tokens"] for r in rows])
