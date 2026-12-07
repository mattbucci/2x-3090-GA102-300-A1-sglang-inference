#!/usr/bin/env python3
"""Back-to-back long generations against the server until DEADLINE seconds have passed; one JSON line per request.
usage: decode_load.py URL OUT DEADLINE_S"""
import json
import sys
import time
import urllib.request

url, out, deadline = sys.argv[1], sys.argv[2], float(sys.argv[3])
prompts = ["Write a very long, detailed story about a lighthouse keeper and the sea.",
           "Explain, step by step and at great length, how a four-stroke engine works.",
           "Write a long, detailed history of the printing press and what it changed."]
t_end, i = time.time() + deadline, 0
with open(out, "a", buffering=1) as f:
    while time.time() < t_end:
        body = json.dumps({"model": "default", "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                           "max_tokens": 6000, "temperature": 0.7}).encode()
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, {"content-type": "application/json"}), timeout=900) as r:
                usage = json.load(r).get("usage", {})
        except Exception as exc:  # noqa: BLE001
            usage = {"error": repr(exc)[:160]}
        f.write(json.dumps({"i": i, "t0": round(t0, 3), "t1": round(time.time(), 3), "usage": usage}) + "\n")
        i += 1
