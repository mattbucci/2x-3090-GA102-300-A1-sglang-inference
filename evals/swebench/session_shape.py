#!/usr/bin/env python3
"""Per-instance agent shape of omp cells from their session stores: tool calls, assistant turns, reasoning and
output tokens (the server's usage counts), rollout seconds and the scored outcome; with two cells, a paired
comparison on their common instances (R9700's looped-Qwen3.8 accounting: turns and thinking per session at the
same resolve rate).

  session_shape.py evals/swebench/runs/<ref-cell> [evals/swebench/runs/<new-cell>] [--out shape.json]
"""
import argparse
import json
import os
import statistics


def cell_shape(cell):
    scores = json.load(open(os.path.join(cell, "scores-docker-summary.json"))).get("per_instance", {})
    preds = {}
    for line in open(os.path.join(cell, "predictions.jsonl")):
        if line.strip():
            p = json.loads(line)
            preds[p["instance_id"]] = p
    out = {}
    for iid, p in preds.items():
        s = dict(tool_calls=0, turns=0, reasoning_tokens=0, output_tokens=0, sessions=0)
        # os.walk, not glob: the omp store lives under a hidden .omp directory, which glob("**") skips
        files = [os.path.join(d, n) for d, _, ns in os.walk(os.path.join(cell, "sessions", iid)) for n in ns
                 if n.endswith(".jsonl")]
        for f in files:
            s["sessions"] += 1
            for line in open(f, errors="replace"):
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                m = e.get("message") if e.get("type") == "message" else None
                if not m or m.get("role") != "assistant":
                    continue
                s["turns"] += 1
                s["tool_calls"] += sum(1 for c in m.get("content") or [] if isinstance(c, dict) and c.get("type") == "toolCall")
                u = m.get("usage") or {}
                s["reasoning_tokens"] += u.get("reasoningTokens") or 0
                s["output_tokens"] += u.get("output") or 0
        s["rollout_s"] = p.get("rollout_seconds")
        s["outcome"] = scores.get(iid, "missing")
        out[iid] = s
    return out


def summary(rows):
    def med(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return statistics.median(v) if v else None

    def tot(k):
        return sum(r[k] or 0 for r in rows)

    return {"n": len(rows), "resolved": sum(r["outcome"] == "resolved" for r in rows),
            "tool_calls_total": tot("tool_calls"), "tool_calls_median": med("tool_calls"),
            "turns_total": tot("turns"), "reasoning_tokens_total": tot("reasoning_tokens"),
            "reasoning_tokens_median": med("reasoning_tokens"), "output_tokens_total": tot("output_tokens"),
            "rollout_s_total": round(tot("rollout_s")), "rollout_s_median": med("rollout_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    shapes = {os.path.basename(c.rstrip("/")): cell_shape(c) for c in a.cells}
    report = {"cells": {k: summary(list(v.values())) for k, v in shapes.items()}}
    if len(a.cells) == 2:
        (ka, A), (kb, B) = shapes.items()
        common = sorted(set(A) & set(B))
        ra, rb = [A[i] for i in common], [B[i] for i in common]
        both = sum(A[i]["outcome"] == "resolved" and B[i]["outcome"] == "resolved" for i in common)
        only_a = sum(A[i]["outcome"] == "resolved" and B[i]["outcome"] != "resolved" for i in common)
        only_b = sum(A[i]["outcome"] != "resolved" and B[i]["outcome"] == "resolved" for i in common)
        report["paired"] = {
            "ref_cell": ka, "new_cell": kb, "n": len(common), "resolved_both": both, "only_ref": only_a,
            "only_new": only_b,
            "ref": summary(ra), "new": summary(rb),
            "fewer_tool_calls_in_new": sum(B[i]["tool_calls"] < A[i]["tool_calls"] for i in common),
            "less_reasoning_in_new": sum(B[i]["reasoning_tokens"] < A[i]["reasoning_tokens"] for i in common),
        }
        report["per_instance"] = {i: {"ref": A[i], "new": B[i]} for i in common}
    print(json.dumps({k: v for k, v in report.items() if k != "per_instance"}, indent=1))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
