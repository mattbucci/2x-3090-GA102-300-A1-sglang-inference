#!/usr/bin/env python3
"""path_divergence.py's check on the depth acceptance sample (runs/acc-*-accept.json, runs/accept-cycles.json).
usage: path_divergence_accept.py <tokenizer path>"""
import json
import os
import sys

from transformers import AutoTokenizer

here = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(here, "runs")
tok = AutoTokenizer.from_pretrained(sys.argv[1])
cycles = json.load(open(os.path.join(RUNS, "accept-cycles.json")))


def load(arm):
    rows = json.load(open(os.path.join(RUNS, f"{arm}-accept.json")))
    groups = [g for g in cycles[arm] if len(g) >= 20]
    assert len(rows) == len(groups)
    return list(zip(rows, groups))


off = load("acc-off")
print("| arm | requests | identical text (of them: identical path) | text differs after the path split | text differs, UNEXPLAINED | median tokens from path split to text split |")
print("|---|---|---|---|---|---|")
for arm in ("acc-off2", "acc-on256", "acc-on64", "acc-on512"):
    same = same_path = sens = bad = 0
    gaps = []
    for (r, g), (r0, g0) in zip(load(arm), off):
        if r["text"] == r0["text"]:
            same += 1
            same_path += g == g0
            continue
        i = next((k for k, (a, b) in enumerate(zip(g, g0)) if a != b), min(len(g), len(g0)))
        t_path = int(sum(g[:i]))
        a, b = tok(r["text"], add_special_tokens=False)["input_ids"], tok(r0["text"], add_special_tokens=False)["input_ids"]
        t_text = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ok = g != g0 and t_path <= t_text + 1
        sens += ok
        bad += not ok
        gaps.append(t_text - t_path)
    gaps.sort()
    print(f"| {arm} | 16 | {same} ({same_path}) | {sens} | {bad} | {gaps[len(gaps) // 2] if gaps else '-'} |")
