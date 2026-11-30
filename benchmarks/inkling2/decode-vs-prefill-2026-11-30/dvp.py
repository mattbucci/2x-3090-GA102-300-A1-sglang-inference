# decode rows against the same server's prefill rows over a probe "streams" receipt (LoopCD off): TV per row
import json, math, sys
d = json.load(open(sys.argv[1]))
def probs(x): return {t: math.exp(lp) for t, lp in x}
def tv(x, y):
    a, b = probs(x), probs(y); return 0.5 * sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))
out = {}
for g in d["generations"]:
    if "prefill" not in g or "top" not in g: continue
    for D, P, th in zip(g["top"], g["prefill"], g["thinking"]):
        if not D or not P: continue
        r = out.setdefault((g["run"], "think" if th else "text"), {"n": 0, "tv": 0.0, "diff": 0, "cn": 0, "ctv": 0.0, "cdiff": 0, "max": 0.0})
        t = tv(D, P); r["n"] += 1; r["tv"] += t; r["max"] = max(r["max"], t); r["diff"] += D[0][0] != P[0][0]
        if math.exp(P[0][1]) < 0.9:  # contested rows: the prefill row's best token holds under 0.9
            r["cn"] += 1; r["ctv"] += t; r["cdiff"] += D[0][0] != P[0][0]
print(" | ".join(f"{k[0][:6]}/{k[1]}: {v['n']} rows meanTV {v['tv']/v['n']:.4f} max {v['max']:.2f} argmax differs {v['diff']}; contested {v['cn']} meanTV {v['ctv']/max(1,v['cn']):.4f} differs {v['cdiff']}" for k, v in sorted(out.items())))
