"""Does a prefill graph compute what the eager prefill computes? (issue #37)

A full prefill graph pads the batch to a captured token bucket (1, 2, 4, ... 256), so a 5-token extend runs as 8 rows.
This gate sends cold prompts of an exact token count N (raw input_ids through /generate, cache flushed before each, one
at a time) and records the prefill row (top-5 log-probabilities of the first token). Bucket-sized N run the same shapes
on both paths; the other N run padded in the graph. Compare an eager boot and a graph boot with --compare:
  bucket_exact_gate.py --port 23334 --out arm-exact.json
  bucket_exact_gate.py --compare eager-exact.json graph-exact.json
"""
import argparse
import json
import math
import sys

import requests

SIZES = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64, 100, 128, 200, 256]
BUCKETS = {1, 2, 4, 8, 16, 32, 64, 128, 256}
TEXT = ("The village had one street, and on that street there was a bakery, a post office and a small school. Every "
        "morning the baker opened his shop before sunrise, and the smell of bread reached the houses at the far end of "
        "the street. People who came to buy bread usually stayed to talk about the weather, the harvest and the price "
        "of flour. In winter the school stove was lit at seven, and the children carried one log each from home. ") * 12


def compare(a_path, b_path):
    a, b = json.load(open(a_path))["rows"], json.load(open(b_path))["rows"]
    print(f"{a_path} vs {b_path}")
    print("| tokens | fills a bucket | rows | bit-identical | max TV over top-5 |")
    print("|---|---|---|---|---|")
    summary = {True: [0, 0], False: [0, 0]}
    for n in SIZES:
        same, tv, rows = 0, 0.0, 0
        for key in a:
            if int(key.split(".")[0]) != n:
                continue
            ta, tb = a[key]["top"], b[key]["top"]
            pa, pb = {t: math.exp(l) for t, l in ta}, {t: math.exp(l) for t, l in tb}
            rows += 1
            same += ta == tb
            tv = max(tv, 0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in set(pa) | set(pb)))
        summary[n in BUCKETS][0] += rows
        summary[n in BUCKETS][1] += same
        print(f"| {n} | {'yes' if n in BUCKETS else 'no'} | {rows} | {same} | {tv:.4f} |")
    print(f"bucket-sized: {summary[True][1]}/{summary[True][0]} bit-identical; padded: {summary[False][1]}/{summary[False][0]} bit-identical")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--out")
    ap.add_argument("--variants", type=int, default=3, help="different texts per size")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    base = f"http://127.0.0.1:{args.port}"
    ids = requests.post(base + "/tokenize", json={"prompt": TEXT}, timeout=60).json()["tokens"]
    assert len(ids) > 256 + 40 * args.variants, len(ids)
    rows = {}
    for n in SIZES:
        for v in range(args.variants):
            requests.post(base + "/flush_cache", timeout=60).raise_for_status()
            start = 1 + 37 * v
            body = {"input_ids": ids[start:start + n], "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                    "return_logprob": True, "top_logprobs_num": 5}
            r = requests.post(base + "/generate", json=body, timeout=600)
            r.raise_for_status()
            m = r.json()["meta_info"]
            assert m["prompt_tokens"] == n and not m.get("cached_tokens"), (n, m["prompt_tokens"], m.get("cached_tokens"))
            rows[f"{n}.{v}"] = {"top": [[t[1], t[0]] for t in m["output_top_logprobs"][0]]}
    with open(args.out, "w") as f:
        json.dump({"sizes": SIZES, "rows": rows}, f, indent=1)
    print(f"wrote {args.out}: {len(rows)} rows")


if __name__ == "__main__":
    sys.exit(main())
