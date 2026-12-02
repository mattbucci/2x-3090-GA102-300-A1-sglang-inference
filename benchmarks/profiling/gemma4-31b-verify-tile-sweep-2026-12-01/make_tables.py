#!/usr/bin/env python3
"""Markdown tables for README.md from results.json (main sweep) and results-fine.json (second pass)."""
import json
import os

D = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(D, "results.json")))
F = json.load(open(os.path.join(D, "results-fine.json")))["fine"]
DEEP, SHAL = "240763", "32731"
SV = dict(block_h=8, block_n=64, warps=8, stages=1, max_splits=40)
SD = dict(block_n=64, warps=8, stages=2, block_h=16, splits=64)


def idx(rows):
    return {json.dumps(r["cfg"], sort_keys=True): r for r in rows}


def us(r):
    return r["full_call"]["median_us"] if r and "full_call" in r else None


def cell(r, base):
    if r is None:
        return "–"
    if "full_call" not in r:
        return "overflow" if "OutOfResources" in r.get("error", "") else "error"
    fc = r["full_call"]
    return f"{fc['median_us']:.0f} ({100 * (fc['median_us'] / base - 1):+.1f} %)"


def chk(r):
    if r is None or "check" not in r:
        return "–"
    c = r["check"]
    ok = c["finite"] and r.get("graph_replay_equals_eager") and c["rel_l2_vs_ref"] < 5e-3
    return f"{'ok' if ok else 'FAIL'} {c.get('max_abs_vs_shipped', 0):.1e} / {c['rel_l2_vs_ref']:.1e}"


def spread(r):
    fc = r["full_call"]
    return f"{fc['min_us']:.0f}–{fc['max_us']:.0f}"


def tile_table(kind, keys, ship):
    a, b = idx(R[kind][DEEP]["tile_sweep"]), idx(R[kind][SHAL]["tile_sweep"])
    base_a, base_b = us(a[json.dumps(ship, sort_keys=True)]), us(b[json.dumps(ship, sort_keys=True)])
    rows = sorted(a.values(), key=lambda r: us(r) if us(r) else 1e12)
    print("| " + " | ".join(keys) + " | 240,763 keys: us (vs shipped) | min–max | 32,731 keys: us (vs shipped) | output: max abs vs shipped / rel-L2 vs fp64 |")
    print("|" + "---|" * (len(keys) + 4))
    for r in rows:
        k = json.dumps(r["cfg"], sort_keys=True)
        mark = " **(shipped)**" if r["cfg"] == ship else ""
        print("| " + " | ".join(str(r["cfg"][x]) for x in keys) + f" | {cell(r, base_a)}{mark} | {spread(r) if 'full_call' in r else '–'} | {cell(b.get(k), base_b)} | {chk(r)} |")


def split_table(kind, tile, key, ship):
    a = [r for r in F[kind][DEEP] if all(r["cfg"][k] == v for k, v in tile.items())]
    b = idx(F[kind][SHAL])
    base_a = us([r for r in a if r["cfg"] == ship][0])
    base_b = us(b[json.dumps(ship, sort_keys=True)])
    print(f"| {key} | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | min–max | output: max abs vs shipped / rel-L2 vs fp64 |")
    print("|---|---|---|---|---|---|---|")
    for r in a:
        rb = b[json.dumps(r["cfg"], sort_keys=True)]
        mark = " **(shipped)**" if r["cfg"] == ship else ""
        print(f"| {r['cfg'][key]} | {cell(r, base_a)}{mark} | {spread(r)} | {r['stage1_only']['median_us']:.0f} | {cell(rb, base_b)} | {spread(rb)} | {chk(r)} |")


print("### verify tile sweep (split bound 40)\n")
tile_table("verify", ["block_h", "block_n", "warps", "stages"], SV)
print("\n### verify split bound, shipped tile (second pass)\n")
split_table("verify", dict(block_h=8, block_n=64, warps=8, stages=1), "max_splits", SV)
print("\n### decode tile sweep (64 splits)\n")
tile_table("decode", ["block_n", "warps", "stages", "block_h"], SD)
for t in (dict(block_n=64, warps=8, stages=2, block_h=16), dict(block_n=32, warps=4, stages=3, block_h=16),
          dict(block_n=64, warps=8, stages=2, block_h=8)):
    print(f"\n### decode split count, tile {t} (second pass)\n")
    # relative to the shipped configuration in every table
    a = [r for r in F["decode"][DEEP] if all(r["cfg"][k] == v for k, v in t.items())]
    b = idx(F["decode"][SHAL])
    base_a = us(idx(F["decode"][DEEP])[json.dumps(SD, sort_keys=True)])
    base_b = us(b[json.dumps(SD, sort_keys=True)])
    sl = idx(F["sliding_decode"])
    print("| splits | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | sliding-window layer (1,023 keys): us | output: max abs vs shipped / rel-L2 vs fp64 |")
    print("|---|---|---|---|---|---|---|")
    for r in a:
        k = json.dumps(r["cfg"], sort_keys=True)
        mark = " **(shipped)**" if r["cfg"] == SD else ""
        print(f"| {r['cfg']['splits']} | {cell(r, base_a)}{mark} | {spread(r)} | {r['stage1_only']['median_us']:.0f} | {cell(b[k], base_b)} | {us(sl[k]):.1f} | {chk(r)} |")
print("\n### guards (main sweep finalists)\n")
for name in ("sliding", "shuffled"):
    for kind, rows in R[name].items():
        print(f"{name} / {kind}:")
        for r in rows:
            print("  ", r["cfg"], us(r), spread(r), chk(r))
