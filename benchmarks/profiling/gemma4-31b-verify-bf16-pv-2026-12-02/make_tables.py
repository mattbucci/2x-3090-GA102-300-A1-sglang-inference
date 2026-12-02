#!/usr/bin/env python
"""Markdown tables (tables.md) from kernel-timing.json."""

import json
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, sys.argv[1] if len(sys.argv) > 1 else "kernel-timing.json")))
SHORT = {"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32": "bf16 x bf16 -> f32",
         "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32": "f16 x f16 -> f32",
         "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32": "tf32 x tf32 -> f32 (k8)",
         "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16": "f16 x f16 -> f16"}

print("### launch signature against the server capture\n")
for s in R["sigcheck"]:
    print(f"- {s['path']} `{s['kernel']}` grid {s['grid']}: identical to the server's = {s['identical_to_server']}")
c = R["sigcheck_copy"]
print(f"- copy kernel `_pv_stage1` (PV aside): identical to the server's = {c['identical_to_server_except_PV']}; {c['compute_dtype']}\n")

print("### tensor-core instructions per warp in the compiled stage-1 kernel (PTX)\n")
print("| tile | kernel | mma.sync instructions | shared memory, B | instruction stream = tree kernel's |")
print("|---|---|---|---|---|")
for tile, d in R["ptx"].items():
    for k, v in d.items():
        name = "tree kernel" if k == "tree" else f"PV {k}: {R['meta']['pv_names'][k]}"
        mma = ", ".join(f"{n} x {SHORT.get(m, m)}" for m, n in v["mma_instructions"].items())
        print(f"| {tile} | {name} | {mma} | {v['shared_bytes']} | {'' if k == 'tree' else ('yes' if v.get('same_ptx_as_tree') else 'no')} |")
print()

for depth, tiles in R["timing"].items():
    print(f"### stage 1, {int(depth):,} keys (us per call, median (min-max) of {R['meta']['repeats']} repeats)\n")
    print("| tile | variant | stage 1 | vs this tile's tree kernel | vs shipped | stage 1 + stage 2 | vs tree |")
    print("|---|---|---|---|---|---|---|")
    ship = tiles["8x64x8"][0]["stage1_only"]["median_us"]
    for tile, rows in tiles.items():
        b1, bf = rows[0]["stage1_only"]["median_us"], rows[0]["full_call"]["median_us"]
        for r in rows:
            tag = "" if r["pv"] is None else f"PV {r['pv']}: "
            if "error" in r:
                print(f"| {tile} | {tag}{r['variant']} | does not build: {r['error'][:60]} ... {r['error'][-110:]} | | | | |")
                continue
            a, f = r["stage1_only"], r["full_call"]
            print(f"| {tile} | {tag}{r['variant']} | {a['median_us']:.0f} ({a['min_us']:.0f}-{a['max_us']:.0f}) | {100 * (a['median_us'] / b1 - 1):+.1f} % | "
                  f"{100 * (a['median_us'] / ship - 1):+.1f} % | {f['median_us']:.0f} ({f['min_us']:.0f}-{f['max_us']:.0f}) | {100 * (f['median_us'] / bf - 1):+.1f} % |")
    print()

for depth, tiles in R["errors"].items():
    for tile, scs in tiles.items():
        print(f"### output error, {int(depth):,} keys, tile {tile}\n")
        print("rel-L2 (max abs) of the stage-1 partial outputs [16 heads, 40 splits, 6 rows, 512] and of the final output "
              "[6 rows, 16 heads, 512] after stage 2.\n")
        print("| inputs | keys that matter (median) | what | stage 1 vs shipped | final vs shipped | stage 1 vs float64 | final vs float64 | worst single row-head, final vs shipped |")
        print("|---|---|---|---|---|---|---|---|")
        for sc, b in scs.items():
            w = b["weights"]["participation_median"]
            f8 = b["fp8_storage_of_v"]
            print(f"| {sc} | {w:.0f} | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | {f8['stage1']['rel_l2']:.1e} ({f8['stage1']['max_abs']:.1e}) | "
                  f"{f8['final']['rel_l2']:.1e} ({f8['final']['max_abs']:.1e}) | |")
            t = b["tree_kernel"]
            print(f"| {sc} | | tree kernel{' (shipped)' if tile == '8x64x8' else ''} | 0 | 0 | {t['stage1_vs_fp64']['rel_l2']:.1e} ({t['stage1_vs_fp64']['max_abs']:.1e}) | "
                  f"{t['final_vs_fp64']['rel_l2']:.1e} ({t['final_vs_fp64']['max_abs']:.1e}) | |")
            for pv, v in b["variants"].items():
                ident = " bit-identical" if v["bit_identical_stage1"] and v["bit_identical_final"] else ""
                print(f"| {sc} | | PV {pv}: {v['variant']} | {v['stage1_vs_shipped']['rel_l2']:.1e} ({v['stage1_vs_shipped']['max_abs']:.1e}){ident} | "
                      f"{v['final_vs_shipped']['rel_l2']:.1e} ({v['final_vs_shipped']['max_abs']:.1e}) | {v['stage1_vs_fp64']['rel_l2']:.1e} ({v['stage1_vs_fp64']['max_abs']:.1e}) | "
                      f"{v['final_vs_fp64']['rel_l2']:.1e} ({v['final_vs_fp64']['max_abs']:.1e}) | {v['final_vs_shipped']['worst_vec_rel_l2']:.1e} |")
        print()
