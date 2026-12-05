#!/usr/bin/env python3
"""Mean next-token NLL of fixed text chunks under the served model (prompt logprobs, no generation).

The same chunks run against two servers compare their language-model fit directly, e.g. a looped preset against
its stock arm (the loop adapter's own gain on its validation set is ~0.0076 nats at T=3). Chunks are cut on
character offsets from each file, so every server sees byte-identical prompts.

  served_text_nll.py --port 23334 --tag qwen4-t3 --files a.txt b.py --chunks 4 --chars 8000 --out nll.json
"""
import argparse
import json
import math
import os

import requests


def chunks(path, n, chars):
    text = open(path, errors="replace").read()
    step = max(chars, (len(text) - chars) // max(n, 1))
    return [text[i : i + chars] for i in range(0, max(len(text) - chars, 1), step)][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--chars", type=int, default=8000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/generate"
    rows, by_file = [], {}
    for path in a.files:
        for k, text in enumerate(chunks(path, a.chunks, a.chars)):
            r = requests.post(url, json={
                "text": text,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": 0,
            }, timeout=600)
            r.raise_for_status()
            lps = [x[0] for x in r.json()["meta_info"]["input_token_logprobs"] if x[0] is not None]
            nll = -sum(lps) / len(lps)
            rows.append({"file": os.path.basename(path), "chunk": k, "tokens": len(lps), "nll": nll})
            by_file.setdefault(os.path.basename(path), []).append((nll, len(lps)))
            print(f"{os.path.basename(path)}[{k}] tokens {len(lps)} nll {nll:.4f}", flush=True)
    summary = {f: sum(n * t for n, t in v) / sum(t for _, t in v) for f, v in by_file.items()}
    total = sum(r["nll"] * r["tokens"] for r in rows) / sum(r["tokens"] for r in rows)
    json.dump({"tag": a.tag, "chars": a.chars, "rows": rows, "per_file": summary, "token_weighted_nll": total},
              open(a.out, "w"), indent=1)
    print(f"{a.tag}: token-weighted NLL {total:.4f} (ppl {math.exp(total):.3f}) over {len(rows)} chunks; "
          + ", ".join(f"{f} {v:.4f}" for f, v in summary.items()))


if __name__ == "__main__":
    main()
