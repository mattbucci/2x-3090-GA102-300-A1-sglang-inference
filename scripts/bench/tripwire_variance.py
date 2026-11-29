#!/usr/bin/env python3
"""Run-to-run variance of the regression tripwire (experiment 11, 3090-K).

Reads N fresh-boot tripwire runs per preset (benchmarks/regression/<preset>-<date>-var<k>.json, written by
`RUN_SUFFIX=var<k> bench_regression.sh arm <preset>`) and reports, per (preset, depth): mean tok/s, CV %,
spread (max-min)/median, the worst single-run deviation from the armed baseline, and how many runs a 10 %
gate would have failed. The flap policy follows from the spread: a spread above half the gate means a
single pass can flap and the compare path should take the median of several.

  python scripts/bench/tripwire_variance.py --date 2026-11-28 --presets gemma4-31b gemma4-31b-spec qwen36 coder-30b

With --telemetry <scripts/gpu_telemetry.sh CSV> --windows <chain log with "[HH:MM:SS] <preset> var<k>" start and
"... rc=" end lines>, it also attests each preset's runs: busy-sample (util >= 50 %) power / SM clock / temperature
per GPU and the share of busy samples carrying each clock-event reason (power cap, thermal, power brake).
"""
import argparse, csv, datetime, glob, json, re, statistics as st

REASONS = {0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake"}


def depth_key(e):
    return "1024" if e["context"] == 1024 else "32768" if e["context"] == 32768 else "deep"


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def telemetry(csv_path, windows_log, date, presets):
    win = {}
    for line in open(windows_log):
        m = re.match(r"\[(\d\d:\d\d:\d\d)\] (\S+) var(\d+)( rc=)?", line)
        if m and m.group(2) in presets:
            t = datetime.datetime.fromisoformat(f"{date}T{m.group(1)}")
            w = win.setdefault(m.group(2), {}).setdefault(m.group(3), [None, None])
            w[1 if m.group(4) else 0] = t
    rows = []
    for r in csv.reader(open(csv_path)):
        if not r or r[0].startswith("timestamp"):
            continue
        r = [x.strip() for x in r]
        try:
            rows.append((datetime.datetime.strptime(r[0][:19], "%Y/%m/%d %H:%M:%S"), int(r[1]), float(r[2]), float(r[3].split()[0]),
                         float(r[4].split()[0]), float(r[6].split()[0]), int(r[10], 16)))
        except (ValueError, IndexError):
            continue
    out = {}
    for p, runs in win.items():
        spans = [(a, b) for a, b in runs.values() if a and b]
        for g in sorted({r[1] for r in rows}):
            busy = [r for r in rows if r[1] == g and r[5] >= 50 and any(a <= r[0] <= b for a, b in spans)]
            if not busy:
                continue
            out.setdefault(p, {})[f"gpu{g}"] = {
                "busy_samples": len(busy),
                "power_w_p50": pct([r[3] for r in busy], .5), "power_w_p95": pct([r[3] for r in busy], .95), "power_w_max": max(r[3] for r in busy),
                "sm_mhz_p50": pct([r[4] for r in busy], .5), "sm_mhz_p5": pct([r[4] for r in busy], .05),
                "temp_c_max": max(r[2] for r in busy),
                "reason_pct": {n: round(100 * sum(bool(r[6] & b) for r in busy) / len(busy), 1) for b, n in REASONS.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--presets", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=10.0)
    ap.add_argument("--baselines", default="benchmarks/baselines.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--telemetry", default=None)
    ap.add_argument("--windows", default=None)
    args = ap.parse_args()
    base = json.load(open(args.baselines))
    report = {"date": args.date, "threshold_pct": args.threshold, "cells": []}
    print(f"{'preset':18} {'depth':>6} {'n':>2} {'mean':>7} {'CV%':>5} {'spread%':>8} {'worst vs base%':>15} {'gate fails':>10}")
    for p in args.presets:
        runs = sorted(glob.glob(f"benchmarks/regression/{p}-{args.date}-var*.json"))
        series = {}
        for f in runs:
            for e in json.load(open(f)).get("context_sweep", []):
                if "tok_per_sec" not in e or e.get("invalid") or e.get("depth_shortfall"):
                    continue
                series.setdefault(depth_key(e), []).append(e["tok_per_sec"])
        for d in ("1024", "32768", "deep"):
            v = series.get(d, [])
            if len(v) < 2:
                continue
            ref = (base.get(p, {}).get(d) or {}).get("tok_per_sec")
            mean, med = st.mean(v), st.median(v)
            cv = 100 * st.stdev(v) / mean
            spread = 100 * (max(v) - min(v)) / med
            devs = [100 * (x - ref) / ref for x in v] if ref else []
            fails = sum(dv < -args.threshold for dv in devs)
            worst = min(devs) if devs else None
            cell = {"preset": p, "depth": d, "n": len(v), "tok_s": v, "mean": round(mean, 2), "cv_pct": round(cv, 2),
                    "spread_pct": round(spread, 2), "baseline": ref, "worst_vs_baseline_pct": round(worst, 2) if worst is not None else None,
                    "gate_fails": fails}
            report["cells"].append(cell)
            print(f"{p:18} {d:>6} {len(v):>2} {mean:7.1f} {cv:5.2f} {spread:8.2f} {('%.2f' % worst) if worst is not None else '-':>15} {fails:>10}")
    worst_spread = max((c["spread_pct"] for c in report["cells"]), default=0)
    report["max_spread_pct"] = worst_spread
    report["policy"] = ("median-of-N compare: some cell's spread exceeds half the gate" if worst_spread > args.threshold / 2
                        else "single pass: every cell's spread stays under half the gate")
    print(f"max spread {worst_spread:.2f}% -> {report['policy']}")
    if args.telemetry and args.windows:
        report["telemetry"] = telemetry(args.telemetry, args.windows, args.date, args.presets)
        for p, gs in report["telemetry"].items():
            for g, t in gs.items():
                hot = ", ".join(f"{n} {v}%" for n, v in t["reason_pct"].items() if v) or "no clock-event reasons"
                print(f"{p:18} {g}: n={t['busy_samples']} power p50/p95/max {t['power_w_p50']:.0f}/{t['power_w_p95']:.0f}/{t['power_w_max']:.0f} W, "
                      f"SM p50/p5 {t['sm_mhz_p50']:.0f}/{t['sm_mhz_p5']:.0f} MHz, max {t['temp_c_max']:.0f} C; {hot}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
