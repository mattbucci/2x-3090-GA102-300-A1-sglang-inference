#!/usr/bin/env python
"""Markdown tables for README.md from weights.json, kernel-timing.json, vk-error.json, reconstruct.json."""

import json
import os

H = os.path.dirname(os.path.abspath(__file__))


def load(n):
    p = os.path.join(H, n)
    return json.load(open(p)) if os.path.exists(p) else None


W, T, E, R = load("weights.json"), load("kernel-timing.json"), load("vk-error.json"), load("reconstruct.json")

if W:
    print("### k_norm weight, 384 unrotated dims\n")
    print("| layer | min abs w | max abs w | below 0.05 | below 0.01 | negative | = 2^-4 x | \\|n\\| at which K leaves the e5m2 normal range |")
    print("|---|---|---|---|---|---|---|---|")
    for r in W["k_norm"]:
        print(f"| {r['layer']} | {r['unrot_min_abs']:.6f} | {r['unrot_max_abs']:.6f} | {r['unrot_lt_0p05']} | {r['unrot_lt_0p01']} | "
              f"{r['unrot_negative']} | {r['unrot_min_abs'] * 16:.4f} | {r['n_at_e5m2_min_normal_for_min_w']:.2e} |")
    print()

if T:
    for depth, rows in T["verify"].items():
        ship = next(r for r in rows if r["variant"].startswith("tree kernel (shipped)"))
        s1, sf = ship["stage1_only"]["median_us"], ship["full_call"]["median_us"]
        print(f"### verify kernel, {int(depth):,} keys (stage 1 alone / full call, us; vs the shipped tree kernel)\n")
        print("| tile | variant | output | stage 1 | min-max | vs shipped | full call | rel-L2 vs fp64 (stock V / derived V) |")
        print("|---|---|---|---|---|---|---|---|")
        for r in rows:
            if "error" in r:
                print(f"| {r['tile']} | {r['variant']} | - | does not compile: {r['error'][:95]} | | | | |")
                continue
            a, f = r["stage1_only"], r["full_call"]
            valid = "valid" if (r["mode"] is None or r.get("output_is_valid")) else "wrong (timing only)"
            print(f"| {r['tile']} | {r['variant']} | {valid} | {a['median_us']:.0f} | {a['min_us']:.0f}-{a['max_us']:.0f} | "
                  f"{100 * (a['median_us'] / s1 - 1):+.1f} % | {f['median_us']:.0f} ({100 * (f['median_us'] / sf - 1):+.1f} %) | "
                  f"{r['rel_l2_vs_stock_fp64']:.1e} / {r['rel_l2_vs_derived_fp64']:.1e} |")
        print()
    for depth, rows in T["decode"].items():
        print(f"### draft / plain-decode kernel, {int(depth):,} keys\n")
        print("| splits | variant | stage 1 | min-max | full call | saving, stage 1 |")
        print("|---|---|---|---|---|---|")
        base = {}
        for r in rows:
            if "full_call" not in r:
                continue
            sp = r["cfg"]["splits"]
            if not r["has_mla"]:
                base[sp] = r["stage1_only"]["median_us"]
            a = r["stage1_only"]
            print(f"| {sp} | {r['variant']} | {a['median_us']:.0f} | {a['min_us']:.0f}-{a['max_us']:.0f} | {r['full_call']['median_us']:.0f} | "
                  f"{'' if not r['has_mla'] else f'{a['median_us'] - base[sp]:+.0f} us ({100 * (a['median_us'] / base[sp] - 1):+.1f} %)'} |")
        print()

if E:
    print("### captured K / V: server-side checks\n")
    print("| layer | rank | rows | c | pool K / V bytes == torch e5m2 cast | unrotated: K == bf16(c V) | unrotated: max rel dev of K from c V | rotated: K == bf16(c V) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in E["layers"]:
        s = r["server_checks"]
        print(f"| {r['layer']} | {r['rank']} | {r['rows']:,} | {r['c']:.6f} | {s['pool_k_equals_torch_cast_min']:.4f} / {s['pool_v_equals_torch_cast_min']:.4f} | "
              f"{100 * s['unrot_k_eq_bf16_cV_frac_min']:.2f} % | {s['unrot_k_vs_cV_rel_max']:.1e} | {100 * s['rot_k_eq_bf16_cV_frac_max']:.2f} % |")
    print("\n### elementwise, 384 unrotated dims (error against the bf16 V)\n")
    print("| layer | rank | stock e5m2 V: rel err rms / max | derived K/c: rel err rms / max | abs err rms / V rms: stock | derived | derived - stock | derived == stock exactly | K subnormal or 0 | K = 0 where V != 0 | error correlation |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in E["layers"]:
        a = r["elementwise_384"]
        print(f"| {r['layer']} | {r['rank']} | {a['stock_rel_err']['rms']:.4f} / {a['stock_rel_err']['max_abs']:.2f} | "
              f"{a['derived_rel_err']['rms']:.4f} / {a['derived_rel_err']['max_abs']:.2f} | {a['stock_abs_err_rms_over_v_rms']:.4f} | "
              f"{a['derived_abs_err_rms_over_v_rms']:.4f} | {a['derived_minus_stock_rms_over_v_rms']:.4f} | "
              f"{100 * a['frac_derived_equals_stock_exactly']:.2f} % | {100 * a['frac_k_subnormal_or_zero']:.3f} % | "
              f"{100 * a['frac_k_zero_v_nonzero']:.4f} % | {a['err_correlation_stock_derived']:.3f} |")
    print("\n### attention output o = sum p V, real queries (rel-L2 per query row x head: median / p90 / p99 / max)\n")
    print("| layer | rank | samples | context | n_eff median | stock vs bf16 V | derived vs bf16 V | derived vs stock | derived err / stock err (median, p90) | derived closer |")
    print("|---|---|---|---|---|---|---|---|---|---|")

    def f4(d):
        return f"{d['p50']:.4f} / {d['p90']:.4f} / {d['p99']:.4f} / {d['max']:.4f}"

    for r in E["layers"]:
        b = r["attention_output"]
        print(f"| {r['layer']} | {r['rank']} | {b['samples']:,} | {b['context_min']:,}-{b['context_max']:,} | {b['attention_n_eff']['p50']:.1f} | "
              f"{f4(b['rel_l2_stock_vs_true'])} | {f4(b['rel_l2_derived_vs_true'])} | {f4(b['rel_l2_derived_vs_stock'])} | "
              f"{b['ratio_derived_err_over_stock_err']['p50']:.3f}, {b['ratio_derived_err_over_stock_err']['p90']:.3f} | "
              f"{100 * b['frac_samples_derived_err_smaller']:.1f} % |")
    print()

if R:
    print("### rebuilt from the checkpoint weights\n")
    print("| layer | hidden states | rows | abs err rms / V rms: stock | derived | derived - stock | derived == stock exactly | rebuilt V vs server V (cos mean / rel-L2) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in R["layers"]:
        a = r["random_hidden_states"]
        print(f"| {r['layer']} | random | {a['rows']} | {a['stock_abs_err_rms_over_v_rms']:.4f} | {a['derived_abs_err_rms_over_v_rms']:.4f} | "
              f"{a['derived_minus_stock_rms_over_v_rms']:.4f} | {100 * a['frac_derived_equals_stock_exactly']:.2f} % | |")
        for a in r.get("real_hidden_states", []):
            v = a.get("rebuilt_V_vs_server_V") or {}
            print(f"| {r['layer']} | real (pid {a['pid']}) | {a['rows']} | {a['stock_abs_err_rms_over_v_rms']:.4f} | {a['derived_abs_err_rms_over_v_rms']:.4f} | "
                  f"{a['derived_minus_stock_rms_over_v_rms']:.4f} | {100 * a['frac_derived_equals_stock_exactly']:.2f} % | "
                  f"{v.get('cos_mean', float('nan')):.5f} / {v.get('rel_l2', float('nan')):.4f} (KV heads {v.get('kv_heads')}) |")
    print()
