#!/usr/bin/env python3
"""Run scripts/bench/bench_long_context.py unchanged and also keep the text of every streamed completion
(the bench stores timings only): requests.post is wrapped, nothing else. usage: bench_capture.py <texts.json> <bench args...>"""
import json
import os
import runpy
import sys

import requests

out_path, bench_args = sys.argv[1], sys.argv[2:]
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts", "bench", "bench_long_context.py")
records = []
_post = requests.post


class Tee:
    def __init__(self, resp, body):
        self.r = resp
        self.rec = {"prompt_chars": len(body["messages"][0]["content"]), "max_tokens": body.get("max_tokens"), "text": "", "usage": None}
        records.append(self.rec)

    def __enter__(self):
        self.r.__enter__()
        return self

    def __exit__(self, *a):
        return self.r.__exit__(*a)

    def __getattr__(self, name):
        return getattr(self.r, name)

    def iter_lines(self, *a, **k):
        for line in self.r.iter_lines(*a, **k):
            if line and line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                try:
                    j = json.loads(line[5:].strip())
                    if j.get("usage"):
                        self.rec["usage"] = j["usage"]
                    for ch in j.get("choices") or []:
                        d = ch.get("delta") or {}
                        self.rec["text"] += (d.get("reasoning_content") or "") + (d.get("content") or "")
                except Exception:
                    pass
            yield line


def post(url, *a, **k):
    r = _post(url, *a, **k)
    if url.endswith("/v1/chat/completions") and k.get("stream"):
        return Tee(r, k["json"])
    return r


requests.post = post
sys.argv = [BENCH] + bench_args
try:
    runpy.run_path(BENCH, run_name="__main__")
finally:
    json.dump(records, open(out_path, "w"), indent=1)
