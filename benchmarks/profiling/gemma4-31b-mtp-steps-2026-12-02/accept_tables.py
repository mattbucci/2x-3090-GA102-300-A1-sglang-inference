#!/usr/bin/env python3
"""Tables for the depth acceptance sample (accept_probe.py, chain2.sh): 8 questions x 2 depths per arm.
Per question: cycles for the 256 tokens, accepted tokens per cycle (server log), streamed tok/s, and
cycle ms = 1000 / tok/s x accepted per cycle. Pooled accepted/cycle = tokens / cycles over the 8 questions."""
import json
import os
import re
import statistics
import sys

here = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(here, "runs")
LOGS = "/var/tmp/mtp-toppages-1202"
ARMS = sys.argv[1:] or ["acc-off", "acc-off2", "acc-on256", "acc-on64", "acc-on512"]
LABEL = {"acc-off": "off", "acc-off2": "off (2nd boot)", "acc-on256": "on, 256 pages", "acc-on64": "on, 64 pages",
         "acc-on512": "on, 512 pages"}


def cycles_from_log(path):
    groups, cur = [], []
    for line in open(path, errors="ignore"):
        if "TP0" not in line:
            continue
        if "Prefill batch" in line:
            if cur:
                groups.append(cur)
                cur = []
        elif "Decode batch" in line:
            m = re.search(r"accept len: ([0-9.]+)", line)
            if m:
                cur.append(float(m.group(1)))
    if cur:
        groups.append(cur)
    return groups


cyc_path = os.path.join(RUNS, "accept-cycles.json")
cycles = json.load(open(cyc_path)) if os.path.exists(cyc_path) else {}
for a in ARMS:
    p = os.path.join(LOGS, f"{a}-batch-lines.log")
    if os.path.exists(p):
        cycles[a] = cycles_from_log(p)
json.dump(cycles, open(cyc_path, "w"))

data = {}
for a in ARMS:
    p = os.path.join(RUNS, f"{a}-accept.json")
    if not os.path.exists(p) or a not in cycles:
        continue
    rows = json.load(open(p))
    groups = [g for g in cycles[a] if len(g) >= 20]
    assert len(groups) == len(rows), (a, len(groups), len(rows))
    for r, g in zip(rows, groups):
        r["n_cycles"], r["tokens"], r["accept"] = len(g), sum(g), sum(g) / len(g)
        r["cycle_ms"] = 1000.0 / r["tok_per_sec"] * r["accept"]
        r["accepts"] = g
    data[a] = rows

depths = ["131K", "250K"]
print("### pooled over the 8 questions\n")
print("| arm | " + " | ".join(f"{d}: cycles / accepted per cycle / mean tok/s / **mean cycle ms**" for d in depths) + " |")
print("|---|" + "---|" * len(depths))
pooled = {}
for a in ARMS:
    if a not in data:
        continue
    cells = []
    for d in depths:
        rs = [r for r in data[a] if r["depth"] == d]
        if not rs:
            cells.append("")
            continue
        cyc, tokens = sum(r["n_cycles"] for r in rs), sum(r["tokens"] for r in rs)
        pooled[(a, d)] = dict(cycles=cyc, accept=tokens / cyc, tok_s=statistics.mean(r["tok_per_sec"] for r in rs),
                              cycle_ms=statistics.mean(r["cycle_ms"] for r in rs), prompt=rs[0]["prompt_tokens"])
        x = pooled[(a, d)]
        cells.append(f"{cyc} / {x['accept']:.3f} / {x['tok_s']:.1f} / **{x['cycle_ms']:.2f}**")
    print(f"| {LABEL.get(a, a)} | " + " | ".join(cells) + " |")
print("\nprompt tokens:", {d: pooled[(ARMS[0], d)]["prompt"] for d in depths if (ARMS[0], d) in pooled})

if "acc-off" in data:
    print("\n### against `off`, question by question (paired)\n")
    print("| arm | depth | accepted per cycle: pooled ratio | questions with more / equal / fewer cycles than off | tok/s: mean ratio (min .. max) | cycle ms: mean delta |")
    print("|---|---|---|---|---|---|")
    for a in ARMS:
        if a == "acc-off" or a not in data:
            continue
        for d in depths:
            rs = [r for r in data[a] if r["depth"] == d]
            os_ = [r for r in data["acc-off"] if r["depth"] == d]
            if not rs:
                continue
            more = sum(r["n_cycles"] > o["n_cycles"] for r, o in zip(rs, os_))
            eq = sum(r["n_cycles"] == o["n_cycles"] for r, o in zip(rs, os_))
            ratios = [r["tok_per_sec"] / o["tok_per_sec"] for r, o in zip(rs, os_)]
            dms = [r["cycle_ms"] - o["cycle_ms"] for r, o in zip(rs, os_)]
            print(f"| {LABEL.get(a, a)} | {d} | {pooled[(a, d)]['accept'] / pooled[('acc-off', d)]['accept']:.3f} | {more} / {eq} / {len(rs) - more - eq} | "
                  f"x{statistics.mean(ratios):.3f} ({min(ratios):.3f} .. {max(ratios):.3f}) | {statistics.mean(dms):+.2f} ms ({statistics.mean(dms) / pooled[('acc-off', d)]['cycle_ms'] * 100:+.1f} %) |")
    print("\n### per question: cycles (accepted per cycle) tok/s\n")
    for d in depths:
        print(f"**{d}**\n")
        print("| arm | " + " | ".join(f"q{i}" for i in range(8)) + " |")
        print("|---|" + "---|" * 8)
        for a in ARMS:
            if a not in data:
                continue
            rs = [r for r in data[a] if r["depth"] == d]
            print(f"| {LABEL.get(a, a)} | " + " | ".join(f"{r['n_cycles']} ({r['accept']:.2f}) {r['tok_per_sec']:.1f}" for r in rs) + " |")
        print()
    print("### identical greedy text against `off` (questions of 8)\n")
    for a in ARMS:
        if a == "acc-off" or a not in data:
            continue
        print(f"- {LABEL.get(a, a)}: " + ", ".join(
            f"{d} {sum(r['text'] == o['text'] for r, o in zip([r for r in data[a] if r['depth'] == d], [o for o in data['acc-off'] if o['depth'] == d]))}/8"
            for d in depths))
