#!/usr/bin/env python3
"""Tables for README.md from runs/*-bench.json, runs/*-texts.json, runs/*-parity-*.json and the per-cycle
accept lengths in the server logs (/var/tmp/mtp-toppages-1202/<arm>-batch-lines.log, the 'Decode batch' lines
of a --decode-log-interval 1 server; compacted into runs/cycles.json so the tables rebuild without the logs).

cycle ms = 1000 / tok/s x accepted tokens per cycle (tok/s alone is not comparable across accepted paths).
"""
import json
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(here, "runs")
LOGS = "/var/tmp/mtp-toppages-1202"
ARMS = sys.argv[1:] or ["off", "on256", "off2", "on256b", "on64", "on512", "on256r5", "on256dense", "on64min0"]
LABEL = {"off": "off", "off2": "off (2nd boot)", "on256": "on, 256 pages", "on256b": "on, 256 pages (2nd boot)",
         "on64": "on, 64 pages", "on512": "on, 512 pages", "on256r5": "on, 256 pages, RESELECT=5",
         "on256dense": "on, 256 pages, dense forced (MIN_KEYS=1e9)", "on64min0": "on, 64 pages, MIN_KEYS=0"}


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


cyc_path = os.path.join(RUNS, "cycles.json")
cycles = json.load(open(cyc_path)) if os.path.exists(cyc_path) else {}
for a in ARMS:
    p = os.path.join(LOGS, f"{a}-batch-lines.log")
    if os.path.exists(p):
        cycles[a] = cycles_from_log(p)
json.dump(cycles, open(cyc_path, "w"))

data = {}
for a in ARMS:
    bp = os.path.join(RUNS, f"{a}-bench.json")
    if not os.path.exists(bp):
        continue
    sweep = json.load(open(bp))["context_sweep"]
    texts = [t for t in json.load(open(os.path.join(RUNS, f"{a}-texts.json"))) if t["max_tokens"] == 256]
    # the bench requests are the first groups of >= 20 cycles in the log (parity probes come after)
    big = [g for g in cycles.get(a, []) if len(g) >= 20][: len(sweep)]
    rows = []
    for i, s in enumerate(sweep):
        g = big[i] if i < len(big) else []
        acc = sum(g) / len(g) if g else float("nan")
        rows.append(dict(ctx=s["context"], actual=s.get("actual_input_tokens"), tok_s=s.get("tok_per_sec"),
                         ttft=s.get("ttft_ms"), n_cycles=len(g), accept=acc, tokens=sum(g),
                         cycle_ms=1000.0 / s["tok_per_sec"] * acc if s.get("tok_per_sec") and g else float("nan"),
                         text=texts[i]["text"] if i < len(texts) else None, accepts=g))
    data[a] = rows

ctxs = [r["ctx"] for r in data.get("off", next(iter(data.values())))]
print("### tok/s, accepted tokens per cycle, cycles for the 256 tokens, cycle ms\n")
print("| arm | " + " | ".join(f"{c}: tok/s / acc / cycles / **cycle ms**" for c in ctxs) + " |")
print("|---|" + "---|" * len(ctxs))
for a in ARMS:
    if a not in data:
        continue
    cells = []
    for c in ctxs:
        r = next((r for r in data[a] if r["ctx"] == c), None)
        cells.append("" if r is None else f"{r['tok_s']} / {r['accept']:.2f} / {r['n_cycles']} / **{r['cycle_ms']:.2f}**")
    print(f"| {LABEL.get(a, a)} | " + " | ".join(cells) + " |")
print("\nactual input tokens:", {r["ctx"]: r["actual"] for r in data.get("off", [])})

print("\n### cycle ms against the mean of the two off boots\n")
if "off" in data and "off2" in data:
    base = {c: (next(r for r in data["off"] if r["ctx"] == c)["cycle_ms"] + next(r for r in data["off2"] if r["ctx"] == c)["cycle_ms"]) / 2 for c in ctxs}
    spread = {c: abs(next(r for r in data["off"] if r["ctx"] == c)["cycle_ms"] - next(r for r in data["off2"] if r["ctx"] == c)["cycle_ms"]) for c in ctxs}
    print("| arm | " + " | ".join(f"{c}" for c in ctxs) + " |")
    print("|---|" + "---|" * len(ctxs))
    print("| off, mean of 2 boots (spread) | " + " | ".join(f"{base[c]:.2f} ms ({spread[c]:.2f})" for c in ctxs) + " |")
    for a in ARMS:
        if a not in data or a in ("off", "off2"):
            continue
        cells = []
        for c in ctxs:
            r = next((r for r in data[a] if r["ctx"] == c), None)
            cells.append("" if r is None else f"{r['cycle_ms'] - base[c]:+.2f} ms ({(r['cycle_ms'] / base[c] - 1) * 100:+.1f} %)")
        print(f"| {LABEL.get(a, a)} | " + " | ".join(cells) + " |")

print("\n### greedy text of the bench requests against `off`\n")
print("| arm | " + " | ".join(str(c) for c in ctxs) + " |")
print("|---|" + "---|" * len(ctxs))


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


for a in ARMS:
    if a not in data or a == "off":
        continue
    cells = []
    for c in ctxs:
        r = next((r for r in data[a] if r["ctx"] == c), None)
        o = next((r for r in data["off"] if r["ctx"] == c), None)
        if r is None or o is None:
            cells.append("")
        elif r["text"] == o["text"]:
            cells.append("identical" + (", same cycles" if r["accepts"] == o["accepts"] else f", cycles {r['n_cycles']} vs {o['n_cycles']}"))
        else:
            cells.append(f"differs after {common_prefix(r['text'], o['text'])} of {len(o['text'])} chars")
    print(f"| {LABEL.get(a, a)} | " + " | ".join(cells) + " |")

print("\n### fixed-prompt greedy parity against `off` (identical outputs / prompts)\n")
print("| arm | 8 short prompts (HumanEval) | 8 mid prompts (about 8K tokens of natural text) |")
print("|---|---|---|")
for a in ARMS:
    if a == "off":
        continue
    cells = []
    for mode in ("short", "mid"):
        pa, po = os.path.join(RUNS, f"{a}-parity-{mode}.json"), os.path.join(RUNS, f"off-parity-{mode}.json")
        if not (os.path.exists(pa) and os.path.exists(po)):
            cells.append("")
            continue
        xa, xo = json.load(open(pa)), json.load(open(po))
        same = sum(x["text"] == y["text"] for x, y in zip(xa, xo))
        extra = "" if same == len(xo) else " (differ at chars " + ", ".join(
            f"{common_prefix(x['text'], y['text'])}/{len(y['text'])}" for x, y in zip(xa, xo) if x["text"] != y["text"]) + ")"
        cells.append(f"{same}/{len(xo)}{extra}; prompt tokens {min(x['prompt_tokens'] for x in xo)}-{max(x['prompt_tokens'] for x in xo)}")
    if any(cells):
        print(f"| {LABEL.get(a, a)} | " + " | ".join(cells) + " |")
