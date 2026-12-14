#!/usr/bin/env python3
"""Which instances read a second installed copy of the package under test, and
how did they score? (issue #49). Read-only.

For every run directory with a predictions.jsonl: the instances whose
transcript holds an installed-copy read (audit_leakage.copy_read — conda base
env, conda package cache, pip's vendored copy) and their verdicts from
scores-docker-summary.json. For comparison, the instances of the same repos
(those with a read in any run) that did not read one.

The output carries instance ids, counts and copy paths only: transcripts embed
the cycle's API key, so no command text or tool output is ever written.

Usage:
    python evals/swebench/installed_copy_reads.py [--runs evals/swebench/runs] [--json out.json] [run ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_leakage as al  # noqa: E402

SECRET_RE = re.compile(r"bearer|api[-_]?key|authorization", re.I)


def repo_of(iid: str) -> str:
    return iid.rsplit("-", 1)[0]


def scan_run(run: Path) -> dict:
    rows = []
    for line in (run / "predictions.jsonl").read_text(errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:   # a row cut short by a killed rollout
            continue
    rows = [r for r in rows if isinstance(r, dict) and r.get("instance_id")]
    try:
        per = json.loads((run / "scores-docker-summary.json").read_text()).get("per_instance") or {}
    except (OSError, ValueError):
        per = {}
    instances = {}
    for row in rows:
        iid = row["instance_id"]
        if not al.package_names(iid):
            continue
        try:
            _src, calls = al.instance_calls(run, iid)
        except Exception as e:  # noqa: BLE001 — one unreadable store must not stop the report
            print(f"  ! {run.name} {iid}: {type(e).__name__}", file=sys.stderr)
            calls = []
        hits = [h for h in (al.copy_read(iid, n, a, o, e) for n, a, o, e in calls) if h]
        v = per.get(iid)
        instances[iid] = {"calls": len(hits), "verdict": v if isinstance(v, str) else None,
                          "paths": sorted({p for h in hits for p in h if not SECRET_RE.search(p)})}
    return {"copy_mask": al.run_copy_mask(run, {r["instance_id"]: r for r in rows}),
            "scored": bool(per), "instances": instances}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(HERE / "runs"), help="directory holding the run directories")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("run", nargs="*", help="run names (default: every one with a predictions.jsonl)")
    args = ap.parse_args()

    scans = {}
    for run in sorted(Path(args.runs).iterdir()):
        if (run / "predictions.jsonl").is_file() and (not args.run or run.name in args.run):
            scans[run.name] = scan_run(run)
    repos = sorted({repo_of(i) for s in scans.values() for i, d in s["instances"].items() if d["calls"]})

    out_runs = {}
    total_read, total_rest, cells = Counter(), Counter(), 0
    for name, s in scans.items():
        same = {i: d for i, d in s["instances"].items() if repo_of(i) in repos}
        read = {i: d for i, d in same.items() if d["calls"]}
        v_read = Counter(d["verdict"] or "unscored" for d in read.values())
        v_rest = Counter(d["verdict"] or "unscored" for i, d in same.items() if i not in read)
        cells += len(same)
        total_read.update(v_read)
        total_rest.update(v_rest)
        out_runs[name] = {
            "rows": len(s["instances"]), "copy_mask": s["copy_mask"], "scored": s["scored"],
            "instances_in_repos_with_reads": len(same), "read": len(read),
            "read_verdicts": dict(v_read), "not_read_verdicts": dict(v_rest),
            "read_instances": [{"instance": i, "calls": d["calls"], "verdict": d["verdict"], "paths": d["paths"]}
                               for i, d in sorted(read.items())],
        }
        print(f"{name:40s} read {len(read):2d} of {len(same):3d}  "
              + " ".join(f"{i.split('__', 1)[1]}[{d['calls']}c,{d['verdict'] or 'unscored'}]"
                         for i, d in sorted(read.items())), flush=True)
    n_read, n_rest = sum(total_read.values()), sum(total_rest.values())
    print(f"\nrepos with a read: {', '.join(repos) or '-'}")
    print(f"cells (instance x run) in those repos: {cells}; read {n_read}: {dict(total_read)}; "
          f"not read {n_rest}: {dict(total_rest)}")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "what": "tool calls that read a second installed copy of the package under test and got content "
                    "back (audit_leakage.copy_read); instance ids, counts and copy paths only",
            "repos_with_reads": repos,
            "totals": {"runs": len(scans), "cells_in_repos_with_reads": cells,
                       "read": n_read, "read_verdicts": dict(total_read),
                       "not_read": n_rest, "not_read_verdicts": dict(total_rest)},
            "runs": out_runs}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
