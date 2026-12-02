#!/usr/bin/env python3
"""One cold natural-text request for the K/V capture: a passage of benchmarks/quality/haystack-platypus.txt
plus a question, greedy, thinking off.  usage: capture_request.py <port> <chars> <out.json>"""
import json
import os
import sys
import time

import requests

port, chars, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
base = f"http://127.0.0.1:{port}"
hay = open(os.path.join(here, "..", "..", "quality", "haystack-platypus.txt")).read()
text = hay
while len(text) < chars:
    text += "\n\n" + hay
passage = text[:chars]
model = requests.get(base + "/v1/models", timeout=30).json()["data"][0]["id"]
fl = requests.post(base + "/flush_cache", timeout=30).status_code
body = {"model": model, "messages": [{"role": "user", "content": passage + "\n\nList the five most important facts "
        "stated in the passage above, one per line."}], "max_tokens": 96, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}}
t0 = time.time()
r = requests.post(base + "/v1/chat/completions", json=body, timeout=3600)
j = r.json()
res = {"status": r.status_code, "flush_status": fl, "seconds": round(time.time() - t0, 1), "usage": j.get("usage"),
       "text": (j.get("choices") or [{}])[0].get("message", {}).get("content"), "chars": chars}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("status", "flush_status", "seconds", "usage")}))
