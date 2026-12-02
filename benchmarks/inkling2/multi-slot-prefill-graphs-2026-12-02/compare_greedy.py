"""Per-request comparison of greedy_gate.py receipts.
usage: compare_greedy.py a.json:serial.r1 b.json:serial.r1 [more pairs as a:run b:run ...]
Prints, per pair, how many of the 24 requests are text-identical (reasoning + content) and where the others diverge."""
import json
import sys


def load(spec):
    path, run = spec.rsplit(":", 1)
    return json.load(open(path))["runs"][run]


def compare_first(a, b):
    """First-token rows: same best token, and the largest log-probability difference over the shared top-5 tokens."""
    same, worst, diffs = 0, 0.0, []
    for key in sorted(a):
        ta, tb = dict(map(tuple, a[key]["top"])), dict(map(tuple, b[key]["top"]))
        if a[key]["top"][0][0] == b[key]["top"][0][0]:
            same += 1
        else:
            diffs.append(key)
        worst = max([worst] + [abs(ta[t] - tb[t]) for t in ta if t in tb])
    return same, worst, diffs


def compare(a, b):
    same, diffs = 0, []
    for key in sorted(a):
        ta = a[key]["reasoning"] + "\x00" + a[key]["content"]
        tb = b[key]["reasoning"] + "\x00" + b[key]["content"]
        if ta == tb:
            same += 1
        else:
            i = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
            diffs.append(f"{key}@{i}/{max(len(ta), len(tb))}")
    return same, diffs


if __name__ == "__main__":
    specs = sys.argv[1:]
    for x, y in zip(specs[0::2], specs[1::2]):
        if ":first." in x:
            same, worst, diffs = compare_first(load(x), load(y))
            print(f"{x.split('/')[-1]:50} vs {y.split('/')[-1]:50}: best token {same}/24 identical, max |dlogprob| over shared top-5 {worst:.4f}" + (f"; differ: {' '.join(diffs)}" if diffs else ""))
            continue
        same, diffs = compare(load(x), load(y))
        print(f"{x.split('/')[-1]:44} vs {y.split('/')[-1]:44}: {same}/24 identical" + (f"; first difference at char: {' '.join(diffs)}" if diffs else ""))
