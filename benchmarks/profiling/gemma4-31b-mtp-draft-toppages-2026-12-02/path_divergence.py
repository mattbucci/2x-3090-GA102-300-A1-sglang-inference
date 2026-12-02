#!/usr/bin/env python3
"""Where does a selection-active arm's greedy text leave the off arm's: before or after the accepted path changed?

For every request whose text differs from `off`: T_path = number of tokens emitted before the first cycle whose
accepted length differs (the per-cycle 'accept len' of the two server logs, runs/cycles.json), T_text = number of
leading tokens the two texts share (the server's tokenizer). The target verify sees the same tokens up to T_text;
a draft-only change can reach the text only through which of those tokens were verified together, so T_path <=
T_text is what path sensitivity predicts, and text that differs on an unchanged path (or T_text < T_path) would
be a leak into the target path.
usage: path_divergence.py <tokenizer path> [arm ...]"""
import json
import os
import sys

from transformers import AutoTokenizer

here = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(here, "runs")
tok = AutoTokenizer.from_pretrained(sys.argv[1])
arms = sys.argv[2:] or ["on256", "on64", "on512", "on256r5", "on64min0", "on256dense", "off2"]
cycles = json.load(open(os.path.join(RUNS, "cycles.json")))


def requests_of(arm):
    """(label, text, accepts) per request in log order: 3 warm-ups, the bench contexts, 8 short, 8 mid."""
    groups = cycles[arm][3:]
    bench = [t for t in json.load(open(os.path.join(RUNS, f"{arm}-texts.json"))) if t["max_tokens"] == 256]
    out = [(f"bench #{i}", t["text"]) for i, t in enumerate(bench)]
    for mode in ("short", "mid"):
        p = os.path.join(RUNS, f"{arm}-parity-{mode}.json")
        if os.path.exists(p):
            out += [(f"{mode} #{i}", r["text"]) for i, r in enumerate(json.load(open(p)))]
    assert len(groups) == len(out), (arm, len(groups), len(out))
    return [(lab, txt, g) for (lab, txt), g in zip(out, groups)]


off = requests_of("off")
n_bench_off = sum(1 for r in off if r[0].startswith("bench"))
print("| arm | request | cycles off / arm | T_path (tokens before the paths split) | T_text (shared leading tokens) | verdict |")
print("|---|---|---|---|---|---|")
summary = {}
for arm in arms:
    rows = requests_of(arm)
    nb = sum(1 for r in rows if r[0].startswith("bench"))
    ref = off[:nb] + off[n_bench_off:]  # an arm with fewer bench contexts ran the first ones
    same_text = same_path = leak = sens = 0
    for (lab, txt, g), (lab0, txt0, g0) in zip(rows, ref):
        assert lab == lab0
        if txt == txt0:
            same_text += 1
            same_path += g == g0
            continue
        i = next((k for k, (a, b) in enumerate(zip(g, g0)) if a != b), min(len(g), len(g0)))
        t_path = int(sum(g[:i]))
        a, b = tok(txt, add_special_tokens=False)["input_ids"], tok(txt0, add_special_tokens=False)["input_ids"]
        t_text = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ok = g != g0 and t_path <= t_text + 1  # the log counts the cycle's bonus token, allow one token of slack
        sens += ok
        leak += not ok
        print(f"| {arm} | {lab} | {len(g0)} / {len(g)} | {t_path} | {t_text} | {'path sensitivity' if ok else 'UNEXPLAINED'} |")
    summary[arm] = dict(requests=len(rows), same_text=same_text, same_text_same_path=same_path, differs_after_path_split=sens, unexplained=leak)
print()
for arm, s in summary.items():
    print(arm, s)
