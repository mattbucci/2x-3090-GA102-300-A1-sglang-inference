#!/usr/bin/env python3
"""One-token chat request every GAP seconds against an idle server; one JSON line per request with epoch times.
usage: wake_requests.py URL OUT N GAP"""
import json
import sys
import time
import urllib.request

url, out, n, gap = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
body = json.dumps({"model": "default", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}).encode()
with open(out, "a", buffering=1) as f:
    for i in range(n):
        t0 = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, body, {"content-type": "application/json"}), timeout=60) as r:
                status = r.status
                r.read()
        except Exception as exc:  # noqa: BLE001
            status = repr(exc)[:160]
        f.write(json.dumps({"i": i, "t0": round(t0, 3), "t1": round(time.time(), 3), "status": status}) + "\n")
        time.sleep(gap)
