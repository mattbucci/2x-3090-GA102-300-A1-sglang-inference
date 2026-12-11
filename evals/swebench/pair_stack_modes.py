#!/usr/bin/env python3
"""Same instances rolled in both stack modes: do the sessions look alike?

Pairs the rows of an image-mode run with the rows of a bind-mode run of the
same preset and scaffold and compares what the agent did: patches, agent time
(first to last entry of the session store — the row's rollout_seconds starts
before the image pull and build), tool calls and the tool mix, and how often a
shell call's output looks like a missing tool, module or path. Read-only.

    python evals/swebench/pair_stack_modes.py <image run> <bind run> [out.json]

Run names are directories under evals/swebench/runs. The answer to "does bind
mode change the result" is the scored cell; this is the rollout-side check
that can be read before scoring. When both runs have a
scores-docker-summary.json the verdicts are paired too (resolved in both, in
one only, in neither; exact McNemar test on the discordant pairs).
"""
import json, re, sys, statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if len(sys.argv) < 3:
    sys.exit(__doc__)
run_a, run_b = HERE / "runs" / sys.argv[1], HERE / "runs" / sys.argv[2]
sys.path.insert(0, str(HERE))
import audit_leakage as al  # noqa: E402

ENV_ERR = re.compile(r"command not found|No such file or directory|ModuleNotFoundError|No module named|not found in PATH|Permission denied", re.I)

def load(run):
    out = {}
    for line in (run / "predictions.jsonl").read_text().splitlines():
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("instance_id"):
            out[d["instance_id"]] = d
    return out

def session(run, iid):
    src, calls = al.instance_calls(run, iid)
    names = Counter(); env_err = 0; errs = 0; shell = 0
    for name, args, outp, err in calls or []:
        names[name] += 1
        errs += int(bool(err))
        blob = (outp or "") if isinstance(outp, str) else json.dumps(outp)
        if name in ("bash", "eval"):
            shell += 1
            env_err += int(bool(ENV_ERR.search(blob[:4000])))
    return {"calls": sum(names.values()), "names": names, "errors": errs, "shell": shell, "env_err": env_err}

from datetime import datetime

def agent_seconds(run, iid):
    """Agent time: first to last timestamp in the instance's session store. (The row's
    rollout_seconds starts before the image pull and build.)"""
    ts = []
    for f in (run / "sessions" / iid).rglob("*.jsonl"):
        for line in f.read_text(errors="replace").splitlines():
            try:
                t = json.loads(line).get("timestamp")
            except Exception:
                continue
            if isinstance(t, str):
                try:
                    ts.append(datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())
                except ValueError:
                    pass
    return round(max(ts) - min(ts), 1) if ts else None

A, B = load(run_a), load(run_b)
common = [i for i in A if i in B]
rows = []
for iid in common:
    a, b = A[iid], B[iid]
    sa, sb = session(run_a, iid), session(run_b, iid)
    pa, pb = (a.get("model_patch") or "").strip(), (b.get("model_patch") or "").strip()
    rows.append({"iid": iid, "crash": ("rollout_error" in a, "rollout_error" in b), "patch": (bool(pa), bool(pb)), "same_patch": pa == pb and bool(pa),
                 "patch_bytes": (len(pa), len(pb)), "seconds": (a.get("rollout_seconds"), b.get("rollout_seconds")),
                 "agent_s": (agent_seconds(run_a, iid), agent_seconds(run_b, iid)),
                 "timeout": (bool(a.get("model_timeout")), bool(b.get("model_timeout"))),
                 "calls": (sa["calls"], sb["calls"]), "shell": (sa["shell"], sb["shell"]), "env_err": (sa["env_err"], sb["env_err"]),
                 "errors": (sa["errors"], sb["errors"]), "setup": b.get("setup_seconds"), "names": (dict(sa["names"]), dict(sb["names"]))})
n = len(rows)
print(f"{sys.argv[1]} (image) vs {sys.argv[2]} (bind): {n} common instances")
def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None
def col(k, j):
    return [r[k][j] for r in rows]
summary = {
    "patched": [sum(col("patch", 0)), sum(col("patch", 1))],
    "patched_both": sum(a and b for a, b in (r["patch"] for r in rows)),
    "identical_patch_text": sum(r["same_patch"] for r in rows),
    "crash_rows": [sum(col("crash", 0)), sum(col("crash", 1))],
    "model_timeouts": [sum(col("timeout", 0)), sum(col("timeout", 1))],
    "wall_seconds_median": [med(col("seconds", 0)), med(col("seconds", 1))],
    "wall_seconds_sum": [round(sum(x or 0 for x in col("seconds", 0))), round(sum(x or 0 for x in col("seconds", 1)))],
    "agent_seconds_median": [med(col("agent_s", 0)), med(col("agent_s", 1))],
    "agent_seconds_sum": [round(sum(x or 0 for x in col("agent_s", 0))), round(sum(x or 0 for x in col("agent_s", 1)))],
    "tool_calls_sum": [sum(col("calls", 0)), sum(col("calls", 1))],
    "shell_calls_sum": [sum(col("shell", 0)), sum(col("shell", 1))],
    "shell_outputs_like_missing_tool_module_path": [sum(col("env_err", 0)), sum(col("env_err", 1))],
    "order": ["image", "bind"],
}
print(f"  rows with a patch:        image {sum(col('patch', 0))}  bind {sum(col('patch', 1))}  (both {sum(a and b for a, b in (r['patch'] for r in rows))}, identical text {sum(r['same_patch'] for r in rows)})")
print(f"  crash rows:               image {sum(col('crash', 0))}  bind {sum(col('crash', 1))}   | model timeouts: image {sum(col('timeout', 0))} bind {sum(col('timeout', 1))}")
print(f"  wall seconds per instance (build + run), median: image {med(col('seconds', 0))}  bind {med(col('seconds', 1))}   sum: image {round(sum(x or 0 for x in col('seconds', 0)))}  bind {round(sum(x or 0 for x in col('seconds', 1)))}")
print(f"  agent seconds (session first to last entry), median: image {med(col('agent_s', 0))}  bind {med(col('agent_s', 1))}   sum: image {round(sum(x or 0 for x in col('agent_s', 0)))}  bind {round(sum(x or 0 for x in col('agent_s', 1)))}")
print("  no patch in bind only:", [r["iid"] for r in rows if r["patch"][0] and not r["patch"][1]], "| in image only:", [r["iid"] for r in rows if r["patch"][1] and not r["patch"][0]])
print(f"  tool calls, median:       image {med(col('calls', 0))}  bind {med(col('calls', 1))}   sum: image {sum(col('calls', 0))}  bind {sum(col('calls', 1))}")
print(f"  shell calls, sum:         image {sum(col('shell', 0))}  bind {sum(col('shell', 1))}")
print(f"  shell calls whose output looks like a missing tool/module/path: image {sum(col('env_err', 0))}  bind {sum(col('env_err', 1))}   ({round(100*sum(col('env_err', 0))/max(1,sum(col('shell', 0))),1)} % vs {round(100*sum(col('env_err', 1))/max(1,sum(col('shell', 1))),1)} %)")
print(f"  tool calls flagged as errors: image {sum(col('errors', 0))}  bind {sum(col('errors', 1))}")
ta, tb = Counter(), Counter()
for r in rows:
    ta.update(r["names"][0]); tb.update(r["names"][1])
print("  tool mix image:", dict(ta.most_common()))
print("  tool mix bind: ", dict(tb.most_common()))
setup = [r["setup"] for r in rows if r["setup"] is not None]
print(f"  bind setup seconds (image pull when not local): median {med(setup)} max {max(setup) if setup else None} sum {round(sum(setup)) if setup else None}")
try:
    from scipy.stats import wilcoxon
    for k in ("agent_s", "calls"):
        d = [(r[k][1] or 0) - (r[k][0] or 0) for r in rows]
        if any(d):
            pv = float(wilcoxon(d).pvalue)
            summary[f"wilcoxon_p_{k}"] = round(pv, 4)
            print(f"  Wilcoxon signed-rank on {k} (bind - image): p = {pv:.3f}; bind lower in {sum(x < 0 for x in d)}, higher in {sum(x > 0 for x in d)} of {n}")
except Exception as e:
    print("  (no scipy:", type(e).__name__, ")")
def verdicts(run):
    f = run / "scores-docker-summary.json"
    return json.loads(f.read_text()).get("per_instance", {}) if f.exists() else None

va, vb = verdicts(run_a), verdicts(run_b)
if va is None or vb is None:
    print("  scores: not there for both runs yet (" + ", ".join(nm for nm, v in ((sys.argv[1], va), (sys.argv[2], vb)) if v is None) + " unscored)")
else:
    from math import comb
    cells = Counter()
    for r in rows:
        a, b = va.get(r["iid"]), vb.get(r["iid"])
        r["verdict"] = (a, b)
        if a is None or b is None:
            cells["unscored"] += 1
        else:
            cells[(a == "resolved", b == "resolved")] += 1
    both, only_a, only_b, neither = cells[(True, True)], cells[(True, False)], cells[(False, True)], cells[(False, False)]
    nd = only_a + only_b
    pv = min(1.0, 2 * sum(comb(nd, k) for k in range(min(only_a, only_b) + 1)) / 2 ** nd) if nd else 1.0
    summary["resolved"] = [both + only_a, both + only_b]
    summary["verdict_pairs"] = {"both": both, "image_only": only_a, "bind_only": only_b, "neither": neither, "unscored": cells["unscored"]}
    summary["mcnemar_exact_p"] = round(pv, 4)
    print(f"  resolved:                 image {both + only_a}  bind {both + only_b}  of {both + only_a + only_b + neither} scored pairs"
          f"  (both {both}, image only {only_a}, bind only {only_b}, neither {neither}; exact McNemar p = {pv:.3f})")
    print("  resolved in image only:", [r["iid"] for r in rows if r.get("verdict") and r["verdict"][0] == "resolved" and r["verdict"][1] not in (None, "resolved")],
          "| in bind only:", [r["iid"] for r in rows if r.get("verdict") and r["verdict"][1] == "resolved" and r["verdict"][0] not in (None, "resolved")])
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps({"image_run": sys.argv[1], "bind_run": sys.argv[2], "pairs": n, "summary": summary, "rows": rows}, indent=1) + "\n")
