"""First-pass vs final-pass gap on Inkling-2-Mini from the LoopCD gate receipts (teacher-forced rows, top-40 each).

usage: onepass_gap.py <final.json> <firstpass.json> [<guided.json>] [--out x.json]
Rows are the probe's "points": one prefill-sampled row per document prefix, the document's own next token as gold.
The guide is simulated on the final pass's top-40 set from the two receipts (a token missing from the first pass's
top-40 takes that list's smallest logprob, which under-states its boost) and checked against a served guided arm.
"""
import json, math, sys
from collections import defaultdict

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out_path = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
if out_path in args: args.remove(out_path)
fin, one = (json.load(open(p))["points"] for p in args[:2])
on = json.load(open(args[2]))["points"] if len(args) > 2 else None
assert len(fin) == len(one) and all(a["doc"] == b["doc"] and a["cut"] == b["cut"] for a, b in zip(fin, one))


def guide(top_r, top_1, strength):
    lr = dict((t, l) for t, l in top_r)
    l1 = dict((t, l) for t, l in top_1)
    floor = min(l1.values())
    pr = sorted((math.exp(l) for l in lr.values()), reverse=True)
    w = strength * (1 - (pr[0] - pr[1]))
    g = {t: l + w * (l - l1.get(t, floor)) for t, l in lr.items()}
    z = math.log(sum(math.exp(v) for v in g.values()))
    return {t: v - z for t, v in g.items()}, w


def renorm(top):
    z = math.log(sum(math.exp(l) for _, l in top))
    return {t: l - z for t, l in top}


def bucket(m):
    return "<0.1" if m < 0.1 else "0.1-0.5" if m < 0.5 else "0.5-0.9" if m < 0.9 else ">=0.9"


STRENGTHS = (0.25, 0.5, 1.0, 2.0)
rows = []
for i, (a, b) in enumerate(zip(fin, one)):
    r, f = renorm(a["top"]), renorm(b["top"])
    pr = sorted((math.exp(v) for v in r.values()), reverse=True)
    top_r, top_1 = max(r, key=r.get), max(f, key=f.get)
    keys = set(r) | set(f)
    tv = 0.5 * sum(abs(math.exp(r.get(t, -99)) - math.exp(f.get(t, -99))) for t in keys)
    row = {"thinking": a["thinking"], "margin": pr[0] - pr[1], "agree": top_r == top_1, "tv": tv, "gold": a["next"],
           "gold_in_final": a["next"] in r, "final_ok": top_r == a["next"], "first_ok": top_1 == a["next"],
           "lp_final": r.get(a["next"]), "lp_first": f.get(a["next"]), "sim": {}}
    for s in STRENGTHS:
        g, w = guide(a["top"], b["top"], s)
        tg = max(g, key=g.get)
        row["sim"][s] = {"ok": tg == a["next"], "changed": tg != top_r, "lp": g.get(a["next"]), "w": w}
    if on is not None:
        o = renorm(on[i]["top"])
        row["on_top"] = max(o, key=o.get)
        row["on_ok"] = row["on_top"] == a["next"]
        g, _ = guide(a["top"], b["top"], 0.5)
        row["sim_matches_on"] = max(g, key=g.get) == row["on_top"]
        row["on_changed"] = row["on_top"] != top_r
    rows.append(row)


def pct(xs):
    xs = list(xs)
    return round(100 * sum(xs) / max(1, len(xs)), 1)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / max(1, len(xs)), 4)


report = {"rows": len(rows), "groups": {}}
groups = {"all": rows, "text": [r for r in rows if not r["thinking"]], "thinking": [r for r in rows if r["thinking"]]}
for name, rs in list(groups.items()):
    for b in ("<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"):
        groups[f"{name} margin {b}"] = [r for r in rs if bucket(r["margin"]) == b]
for name, rs in groups.items():
    if not rs:
        continue
    gold = [r for r in rs if r["gold_in_final"] and r["lp_first"] is not None]
    g = {"n": len(rs), "first_vs_final_top1_disagree_pct": pct(not r["agree"] for r in rs), "mean_tv": mean(r["tv"] for r in rs),
         "gold_top1_pct": {"final": pct(r["final_ok"] for r in rs), "first_pass": pct(r["first_ok"] for r in rs)},
         "gold_rows_scored_for_nll": len(gold),
         "gold_mean_logprob": {"final": mean(r["lp_final"] for r in gold), "first_pass": mean(r["lp_first"] for r in gold)}}
    for s in STRENGTHS:
        g["gold_top1_pct"][f"sim {s}"] = pct(r["sim"][s]["ok"] for r in rs)
        g["gold_mean_logprob"][f"sim {s}"] = mean(r["sim"][s]["lp"] for r in gold)
        g.setdefault("argmax_changed_pct", {})[f"sim {s}"] = pct(r["sim"][s]["changed"] for r in rs)
        fl = [r for r in rs if r["sim"][s]["changed"]]
        g.setdefault("flips", {})[f"sim {s}"] = {"n": len(fl), "to_gold": sum(r["sim"][s]["ok"] for r in fl),
                                                 "from_gold": sum(r["final_ok"] for r in fl)}
    if on is not None:
        g["served_on"] = {"gold_top1_pct": pct(r["on_ok"] for r in rs), "argmax_changed_pct": pct(r["on_changed"] for r in rs),
                          "sim0.5_argmax_matches_served_pct": pct(r["sim_matches_on"] for r in rs)}
    report["groups"][name] = g

for name in ("all", "text", "thinking"):
    g = report["groups"].get(name)
    if not g: continue
    print(f"== {name}: n={g['n']}  first-pass top-1 differs from final on {g['first_vs_final_top1_disagree_pct']} %  mean TV {g['mean_tv']}")
    print("   gold top-1 %:", g["gold_top1_pct"])
    print("   gold mean logprob (", g["gold_rows_scored_for_nll"], "rows ):", g["gold_mean_logprob"])
    print("   argmax changed %:", g["argmax_changed_pct"], " flips:", g["flips"])
    if "served_on" in g: print("   served guided arm:", g["served_on"])
    for b in ("<0.1", "0.1-0.5", "0.5-0.9", ">=0.9"):
        h = report["groups"].get(f"{name} margin {b}")
        if h: print(f"   margin {b:8s} n={h['n']:5d} disagree {h['first_vs_final_top1_disagree_pct']:5.1f} %  gold top-1 final {h['gold_top1_pct']['final']:5.1f} first {h['gold_top1_pct']['first_pass']:5.1f} sim0.5 {h['gold_top1_pct']['sim 0.5']:5.1f} sim1.0 {h['gold_top1_pct']['sim 1.0']:5.1f}  flips@1.0 {h['flips']['sim 1.0']}")
if out_path:
    json.dump(report, open(out_path, "w"), indent=1)
