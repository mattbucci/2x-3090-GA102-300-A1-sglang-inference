#!/usr/bin/env python3
"""Reroll just the infrastructure-failure instances from a predictions.jsonl.

Workflow:
  1. Audit (audit_predictions.py classification) — find infra-failure instances.
  2. Strip those from predictions.jsonl (back up to predictions.jsonl.pre-reroll).
  3. Re-roll JUST those instances against the currently-running SGLang server.
  4. (Optional) re-score the full predictions.jsonl.

The contract: an infra-failure instance was never given a fair chance at a
model verdict (server unreachable, scaffold misconfigured, GPU crash, etc.).
Re-rolling it produces a real model prediction. Re-scoring is left to the
caller — run `score_docker.py` after this completes.

A server MUST already be running and serving the model at the same URL the
original rollout used (default http://127.0.0.1:23334). This script does
NOT launch a server.

Usage:
    python evals/swebench/reroll_infra_failures.py \\
        --cell evals/swebench/runs/coder-30b-eval-little-coder-v2 \\
        --model sglang/coder-30b-eval \\
        --served-name coder-30b-eval \\
        --scaffold little-coder
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

# Import the audit classifier + the rollout's scaffold roster / pin guard
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_predictions import classify_log, INFRA_PATTERNS  # noqa: E402
from docker_rollout import (SUPPORTED_SCAFFOLDS, check_cell_pin, default_copy_mask,  # noqa: E402
                            default_stack_mode)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", required=True,
                    help="Run-dir for the (preset, scaffold) cell, e.g. "
                         "evals/swebench/runs/coder-30b-eval-little-coder-v2")
    ap.add_argument("--model", required=True,
                    help="docker_rollout --model value (e.g. sglang/coder-30b-eval)")
    ap.add_argument("--served-name", required=True,
                    help="docker_rollout --served-name value")
    # the full roster: the hand-written 3-name list rejected every other lane
    # at Phase 4 (argparse rc=2, cell left with its infra rows — latent until
    # 2026-10-09, no cycle had reached Phase 4 before)
    ap.add_argument("--scaffold", required=True, choices=SUPPORTED_SCAFFOLDS)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--max-empty-streak", type=int, default=30,
                    help="docker_rollout.py abort threshold for the re-roll pass; the lane runs at 30. "
                         "The re-roll set is hard by selection (every pre-capture wall re-rolls since "
                         "2026-10-08), so the rollout default of 10 would abort it mid-list.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would be re-rolled, don't actually do it")
    args = ap.parse_args()

    cell_dir = Path(args.cell).resolve()
    pred_path = cell_dir / "predictions.jsonl"
    logs_dir = cell_dir / "logs"
    if not pred_path.exists():
        print(f"ERROR: predictions.jsonl not found at {pred_path}", file=sys.stderr)
        return 2

    # 0. Pin guard BEFORE the strip: a cell rolled under another scaffold pin
    # (the pre-2026-10-09 little-coder control, pi 0.68) must not be re-rolled
    # by this code's pin — rename it with a quarantine suffix instead.
    # ... and under the stack mode the re-roll will use (the docker_rollout.py
    # child reads the same $SWEBENCH_STACK_MODE): refuse here, before any row
    # is stripped, rather than in the child after the strip.
    # ... and under the copy mask setting it will use ($SWEBENCH_COPY_MASK, same reason).
    ok, msg = check_cell_pin(pred_path, args.scaffold, stack_mode=default_stack_mode(),
                             copy_mask=default_copy_mask())
    print(f"  {msg}")
    if not ok:
        return 2

    # 1. Audit: read predictions + classify
    preds = []
    with pred_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            try: preds.append(json.loads(line))
            except json.JSONDecodeError: pass

    infra_ids = []
    keep = []
    for d in preds:
        iid = d["instance_id"]
        patch = d.get("model_patch", "") or ""
        log_path = logs_dir / f"{iid}.log"
        log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
        cat, _match = classify_log(log_text, d.get("rollout_returncode"), patch,
                                     d.get("rollout_seconds", 0), d.get("patch_source"))
        if cat.startswith("infra_"):
            infra_ids.append(iid)
        else:
            keep.append(d)

    # A re-roll pass that died mid-way (server dead -> docker_rollout rc 77, the
    # wrapper relaunches the server and reruns us) stripped its infra rows and
    # never re-drew them: absent from predictions.jsonl, present in the newest
    # .pre-reroll backup. Owed, so a rerun of this script is a resume.
    present = {d["instance_id"] for d in preds}
    backups = sorted(cell_dir.glob("predictions.jsonl.pre-reroll*"), key=lambda q: q.stat().st_mtime)
    owed = []
    if backups:
        for line in backups[-1].read_text().splitlines():
            try:
                iid = json.loads(line)["instance_id"]
            except Exception:
                continue
            if iid not in present and iid not in infra_ids and iid not in owed:
                owed.append(iid)
    infra_ids.extend(owed)

    print(f"  total predictions:   {len(preds)}")
    print(f"  infra failures:      {len(infra_ids) - len(owed)}")
    if owed:
        print(f"  owed from {backups[-1].name}: {len(owed)} (stripped by an earlier pass, never re-drawn)")
    print(f"  keeping:             {len(keep)}")
    if not infra_ids:
        print(f"  no infra failures to re-roll — exiting cleanly")
        return 0

    if args.dry_run:
        print(f"  --dry-run: would re-roll {len(infra_ids)} instances")
        for iid in infra_ids[:10]:
            print(f"    {iid}")
        return 0

    # 2. Backup + strip. Never overwrite an earlier backup: a resumed cycle
    # re-audits a partially re-rolled cell and strips again, and the first
    # backup is the only copy of the lane's first draws (the paired-sample and
    # audit_predictions receipts read it).
    backup = pred_path.with_suffix(".jsonl.pre-reroll")
    n = 1
    while backup.exists():
        backup = pred_path.with_suffix(f".jsonl.pre-reroll.{n}")
        n += 1
    shutil.copy(pred_path, backup)
    with pred_path.open("w") as fh:
        for d in keep:
            fh.write(json.dumps(d) + "\n")
    print(f"  stripped — backup at: {backup.name}")
    print(f"  predictions.jsonl now has: {len(keep)} entries")

    # 3. Re-roll just the infra IDs
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable, str(repo_root / "evals/swebench/docker_rollout.py"),
        "--model", args.model,
        "--served-name", args.served_name,
        "--scaffold", args.scaffold,
        "--out", str(cell_dir),
        "--skip-existing",
        "--timeout", str(args.timeout),
        "--max-empty-streak", str(args.max_empty_streak),
        "--instance-ids", *infra_ids,
    ]
    print(f"\n+ {' '.join(cmd[:8])} ... ({len(infra_ids)} instance-ids)")
    rc = subprocess.run(cmd).returncode
    print(f"\n  re-roll exited rc={rc}")

    # 4. Report
    new_count = sum(1 for _ in pred_path.open())
    print(f"  predictions.jsonl now has: {new_count} entries (was {len(keep)}, added {new_count - len(keep)})")
    if new_count < len(preds):
        print(f"  ! re-roll missed {len(preds) - new_count} instances; check rollout log")
    return rc


if __name__ == "__main__":
    sys.exit(main())
