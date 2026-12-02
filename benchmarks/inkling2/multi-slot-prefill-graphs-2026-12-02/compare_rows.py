"""Compare prefill_row_gate.py receipts row by row.
usage: compare_rows.py a.json:serial.r1 b.json:serial.r1 [a:run b:run ...]
Per pair: rows with the same best token, rows that are bit-identical (same top-5 ids and log-probabilities), the largest
|d logprob| of the best token, and the largest total-variation distance over the top-5 (a lower bound of the true TV).
Rows are split into "sure" (best token >= 0.9 in the first receipt) and "open"."""
import json
import math
import sys


def load(spec):
    path, run = spec.rsplit(":", 1)
    return json.load(open(path))["runs"][run]


def compare(a, b):
    stats = {"sure": [0, 0, 0, 0.0, 0.0], "open": [0, 0, 0, 0.0, 0.0]}  # rows, same best, bit-identical, max dlogp, max tv
    flips = []
    for key in sorted(a):
        ta, tb = a[key]["top"], b[key]["top"]
        pa, pb = {t: math.exp(l) for t, l in ta}, {t: math.exp(l) for t, l in tb}
        s = stats["sure" if math.exp(ta[0][1]) >= 0.9 else "open"]
        s[0] += 1
        s[1] += ta[0][0] == tb[0][0]
        s[2] += ta == tb
        if ta[0][0] == tb[0][0]:
            s[3] = max(s[3], abs(ta[0][1] - tb[0][1]))
        else:
            flips.append(key)
        s[4] = max(s[4], 0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in set(pa) | set(pb)))
    return stats, flips


if __name__ == "__main__":
    specs = sys.argv[1:]
    for x, y in zip(specs[0::2], specs[1::2]):
        stats, flips = compare(load(x), load(y))
        parts = [f"{k}: best {s[1]}/{s[0]}, bit-identical {s[2]}/{s[0]}, max |dlogp| {s[3]:.4f}, max TV {s[4]:.4f}" for k, s in stats.items()]
        print(f"{x.split('/')[-1]:38} vs {y.split('/')[-1]:38} | " + " | ".join(parts) + (f" | best token differs: {' '.join(flips)}" if flips else ""))
