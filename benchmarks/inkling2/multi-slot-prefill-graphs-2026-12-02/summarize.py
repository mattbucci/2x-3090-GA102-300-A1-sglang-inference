"""Tables of the issue #37 A/B from the receipts in this folder. usage: summarize.py arm [arm ...]"""
import json
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
arms = sys.argv[1:]


def load(name):
    try:
        return json.load(open(os.path.join(here, name)))
    except FileNotFoundError:
        return None


print("## boot")
print("| arm | prefill graph capture | graph memory (GB a rank) | KV pool (tokens) | GPU memory left after boot (GB) | request slots |")
print("|---|---|---|---|---|---|")
for a in arms:
    b = load(f"{a}-boot-and-batches.json")
    if not b:
        continue
    g = next((c for c in b["captures_tp0"] if "prefill" in c["graph"]), None)
    print(f"| {a} | {'%.1f s' % g['elapsed_s'] if g else 'none'} | {'%.2f' % g['mem_gb'] if g else '-'} | {b['max_total_num_tokens']:,} | "
          f"{b['available_gpu_mem_after_boot_gb']} | {b['max_running_requests']} |")

print("\n## follow-up first token, one request at a time (measure_extend_cost.py, median of 5, ms)")
cells = {}
for a in arms:
    t = load(f"{a}-turns.json")
    if not t:
        continue
    for r in t["results"]:
        for row in r["extend_rows"]:
            key = (r["requested_depth"], row["suffix_tokens_requested"])
            new = row["actual_prompt_tokens"] - (row["cached_tokens"] or 0)
            cells.setdefault(key, {})[a] = (row["median_ttft_ms"], new, row["cache_hit_verified"], r["decode_reference"]["tpot_ms"])
print("| prefix | suffix asked | new tokens served | " + " | ".join(arms) + " |")
print("|---|---|---|" + "---|" * len(arms))
for (depth, k), v in sorted(cells.items()):
    new = sorted({x[1] for x in v.values()})
    print(f"| {depth:,} | +{k} | {'/'.join(map(str, new))} | " + " | ".join(f"{v[a][0]:.0f}" if a in v else "-" for a in arms) + " |")

for kind, title in (("followups-sync", "follow-ups released together (TTFT ms, p50 / p90 / max over 5 rounds)"),
                    ("followups-bg15", "follow-ups while 15 other requests decode (TTFT ms, p50 / p90 / max over 10 rounds)")):
    print(f"\n## {title}")
    cells = {}
    for a in arms:
        t = load(f"{a}-{kind}.json")
        if not t:
            continue
        for c in t["cells"]:
            cells.setdefault((c["concurrent"], c["suffix_tokens"]), {})[a] = c
    print("| at once | suffix asked | new tokens each | " + " | ".join(arms) + " |")
    print("|---|---|---|" + "---|" * len(arms))
    for (n, k), v in sorted(cells.items()):
        new = sorted({f"{c['new_tokens_min']}..{c['new_tokens_max']}" for c in v.values()})
        print(f"| {n} | +{k} | {'/'.join(new)} | " + " | ".join(
            f"{v[a]['ttft_ms_p50']:.0f} / {v[a]['ttft_ms_p90']:.0f} / {v[a]['ttft_ms_max']:.0f}" if a in v else "-" for a in arms) + " |")

print("\n## fan-out shape (total output tok/s)")
print("| test | n | " + " | ".join(arms) + " |")
print("|---|---|" + "---|" * len(arms))
rows = {}
for a in arms:
    try:
        for l in open(os.path.join(here, f"{a}-conc.log")):
            m = re.match(r"n=\s*(\d+):\s+([\d.]+) tok/s", l)
            if m:
                rows.setdefault(("conc.py (short prompts)", int(m.group(1))), {})[a] = m.group(2)
        for l in open(os.path.join(here, f"{a}-conc-ctx.log")):
            m = re.match(r"n=(\d+) ctx~(\d+) cached ([\d.]+): total ([\d.]+)", l)
            if m:
                rows.setdefault(("conc_ctx.py 8000", int(m.group(1))), {})[a] = f"{m.group(4)} (ctx {m.group(2)}, cached {m.group(3)})"
    except FileNotFoundError:
        pass
for (test, n), v in sorted(rows.items()):
    print(f"| {test} | {n} | " + " | ".join(v.get(a, "-") for a in arms) + " |")

print("\n## prefill batches by phase: batches / through a graph / of those multi-request / batches of <=256 tokens")
phases = []
data = {}
for a in arms:
    b = load(f"{a}-boot-and-batches.json")
    if not b:
        continue
    for p, c in b["prefill_batches_by_phase"].items():
        if p not in phases:
            phases.append(p)
        data.setdefault(p, {})[a] = c
print("| phase | " + " | ".join(arms) + " |")
print("|---|" + "---|" * len(arms))
for p in phases:
    if p in ("boot", "end"):
        continue
    print(f"| {p} | " + " | ".join(
        f"{data[p][a].get('batches', 0)} / {data[p][a].get('graph', 0)} / {data[p][a].get('graph_multi_req', 0)} / {data[p][a].get('le256', 0)}"
        if a in data[p] else "-" for a in arms) + " |")

print("\n## log scan")
for a in arms:
    b = load(f"{a}-boot-and-batches.json")
    if b:
        print(f"- {a}: tracebacks {b['tracebacks']}, error lines {b['error_lines']}, fallback/unguided lines {sum(b['fallback_or_unguided_lines'].values())} "
              f"({'; '.join(k[:60] for k in b['fallback_or_unguided_lines'])})")
