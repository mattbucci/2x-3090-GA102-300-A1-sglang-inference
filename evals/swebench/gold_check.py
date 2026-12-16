#!/usr/bin/env python3
"""Does the dataset's own patch resolve on this host's scorer? (issue #51)

A scorer on which the gold patch fails measures its environment, not the model: no patch can resolve that instance.
The psf/requests suites calling the public httpbin.org are the known case here. Run this check after a change to
the scorer or the eval images, and whenever a group of instances stops resolving in every cell. Ported from the
R9700 rig (their commits 991301a, b72ede6).

  # 1. predictions holding the gold patch: named instances, an id prefix, every instance no recent cell resolved,
  #    or the whole dataset. Work in a scratch directory: the harness writes logs/ and its report to the CWD.
  mkdir -p /var/tmp/gold-check/gold-requests && cd /var/tmp/gold-check
  gold_check.py make gold-requests/predictions.jsonl --prefix psf__requests-
  gold_check.py make gold/predictions.jsonl psf__requests-1963 django__django-15789
  gold_check.py make gold/predictions.jsonl --never-resolved <repo>/evals/swebench/runs --since 2026-11-01
  gold_check.py make gold/predictions.jsonl --all

  # 2. score them like a cell (SGLang server stopped; the run id is the predictions' directory name)
  score_docker.py --predictions gold-requests/predictions.jsonl

  # 3. per-instance verdicts with the failing tests (the arm is the directory step 2 ran in, the one holding logs/)
  gold_check.py summary gold-requests/gold-summary.json gold=.

Every UNRESOLVED row of step 3 is an instance this host cannot score.
"""
import argparse, collections, datetime, glob, json, os, sys

DATASET = "SWE-bench/SWE-bench_Lite"


def never_resolved(runs_dir, since, min_applied):
    """Instances with at least `min_applied` applied patches and no resolve in the cells scored since `since`.

    Reads score_docker.py's scores-docker-summary.json (per_instance: id -> resolved / unresolved / ...; an
    unresolved instance is one whose patch applied and whose tests ran) and the R9700 scorer's scores.jsonl rows.
    """
    t0 = datetime.datetime.strptime(since, "%Y-%m-%d").timestamp()
    tally = collections.defaultdict(collections.Counter)
    for sm in glob.glob(os.path.join(runs_dir, "*", "scores-docker-summary.json")):
        if os.path.getmtime(sm) < t0:
            continue
        try:
            per = json.load(open(sm, errors="replace")).get("per_instance") or {}
        except ValueError:
            continue
        for iid, label in per.items():
            key = "resolved" if label == "resolved" else ("applied" if label == "unresolved" else "no_patch")
            tally[iid][key] += 1
    for sc in glob.glob(os.path.join(runs_dir, "*", "scores.jsonl")):
        if os.path.getmtime(sc) < t0:
            continue
        for line in open(sc, errors="replace"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            key = "resolved" if r.get("resolved") else ("applied" if r.get("patch_applied") else "no_patch")
            tally[r.get("instance_id", "")][key] += 1
    return sorted(i for i, c in tally.items() if i and c["resolved"] == 0 and c["applied"] >= min_applied)


def make(a):
    from datasets import load_dataset
    want = set(a.ids)
    if a.never_resolved:
        want |= set(never_resolved(a.never_resolved, a.since, a.min_applied))
    rows = list(load_dataset(a.dataset, split="test"))
    for prefix in a.prefix:
        want |= {r["instance_id"] for r in rows if r["instance_id"].startswith(prefix)}
    if a.all:
        want = {r["instance_id"] for r in rows}
    if not want:
        sys.exit("no instance ids")
    n = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            if r["instance_id"] in want:
                f.write(json.dumps({"instance_id": r["instance_id"], "model_name_or_path": "gold", "model_patch": r["patch"]}) + "\n")
                n += 1
    print(f"wrote {n} of {len(want)} gold patches to {a.out}")
    return 0 if n == len(want) else 1


def summarize_arm(score_dir):
    """Verdict, failing tests and network symptoms per instance, from the harness reports under the directory the
    scorer ran in (the one that holds logs/run_evaluation)."""
    arm = {}
    for rep in sorted(glob.glob(os.path.join(score_dir, "logs", "run_evaluation", "*", "*", "*", "report.json"))):
        iid = rep.split(os.sep)[-2]
        try:
            v = list(json.load(open(rep)).values())[0]
        except (ValueError, IndexError) as e:
            arm[iid] = {"error": str(e)}
            continue
        ts = v.get("tests_status", {})
        to = os.path.join(os.path.dirname(rep), "test_output.txt")
        txt = open(to, errors="replace").read() if os.path.exists(to) else ""
        arm[iid] = {
            "resolved": bool(v.get("resolved")),
            "patch_applied": bool(v.get("patch_successfully_applied")),
            "f2p_ok": len(ts.get("FAIL_TO_PASS", {}).get("success", [])),
            "f2p_fail": ts.get("FAIL_TO_PASS", {}).get("failure", []),
            "p2p_ok": len(ts.get("PASS_TO_PASS", {}).get("success", [])),
            "p2p_fail": ts.get("PASS_TO_PASS", {}).get("failure", []),
            "cert_verify_failed": txt.count("CERTIFICATE_VERIFY_FAILED"),
            "http_429": txt.count(" 429") + txt.count("TOO MANY REQUESTS"),
        }
    return arm


def summary(a):
    out = {}
    for spec in a.arms:
        label, _, d = spec.partition("=")
        arm = out[label] = summarize_arm(d)
        print(f"{label}: resolved {sum(1 for x in arm.values() if x.get('resolved'))} of {len(arm)}")
        for iid, x in arm.items():
            if "error" in x:
                print("  ", iid, "ERROR", x["error"])
                continue
            fails = x["f2p_fail"] + x["p2p_fail"]
            print("  ", iid, "resolved" if x["resolved"] else "UNRESOLVED",
                  f"F2P {x['f2p_ok']}/{x['f2p_ok'] + len(x['f2p_fail'])}", f"P2P {x['p2p_ok']}/{x['p2p_ok'] + len(x['p2p_fail'])}",
                  f"cert {x['cert_verify_failed']} 429 {x['http_429']}", "| fails:", ", ".join(t.split("::")[-1] for t in fails[:6]))
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="write gold predictions")
    m.add_argument("out")
    m.add_argument("ids", nargs="*")
    m.add_argument("--prefix", action="append", default=[], metavar="ID_PREFIX",
                   help="add every instance whose id starts with this (psf__requests- is the six requests instances)")
    m.add_argument("--all", action="store_true", help="every instance of the dataset (the scorer's own receipt)")
    m.add_argument("--never-resolved", metavar="RUNS_DIR", help="add every instance no cell under RUNS_DIR resolved")
    m.add_argument("--since", default="2026-11-01", help="only cells scored on or after this date (YYYY-MM-DD)")
    m.add_argument("--min-applied", type=int, default=10, help="with at least this many applied patches")
    m.add_argument("--dataset", default=DATASET)
    m.set_defaults(fn=make)
    s = sub.add_parser("summary", help="per-instance verdicts of scored arms")
    s.add_argument("out")
    s.add_argument("arms", nargs="+", metavar="LABEL=SCORER_CWD")
    s.set_defaults(fn=summary)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
