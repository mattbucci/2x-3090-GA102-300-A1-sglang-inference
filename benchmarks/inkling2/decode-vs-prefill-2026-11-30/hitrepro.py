# Issue #36 repro: one prefix, cold prefill row against the cache-hit row of the same request repeated, for several
# prefixes (two that disagree, two that agree) and several lengths past the snapshot boundary.
import json, math, sys
sys.path.insert(0, "/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference/scripts/eval")
import inkling2_loopcd_probe as P
base = "http://127.0.0.1:23334"
src = json.load(open("/var/tmp/loopcd/c3/one-fp8-streams.json"))
def tv(x, y):
    a = {t: math.exp(lp) for t, lp in x}; b = {t: math.exp(lp) for t, lp in y}
    return 0.5 * sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))
gens = {g["prompt"]: g for g in src["generations"] if g["run"] == "single"}
rows = []
for name, js in (("pytest@461", (0, 5, 20, 39, 46)), ("disk@252", (0, 3, 5, 7, 17, 33)), ("train@206", (5, 24)), ("merge@274", (5, 24)), ("disk@511", (0, 2, 11))):
    g = gens[name]
    for j in js:
        prefix = g["prompt_ids"] + g["ids"][:j]
        P.post(base, "/flush_cache"); c = P.generate(base, prefix)
        h = P.generate(base, prefix)
        h2 = P.generate(base, prefix)
        r = {"prompt": name, "j": j, "prefix": len(prefix), "hit_cached": h["cached"], "new_tokens": len(prefix) - (h["cached"] or 0),
             "cold_vs_hit": round(tv(c["top"][0], h["top"][0]), 4), "hit_vs_hit": round(tv(h["top"][0], h2["top"][0]), 4),
             "cold_top": c["top"][0][0], "hit_top": h["top"][0][0]}
        rows.append(r); print(r, flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
