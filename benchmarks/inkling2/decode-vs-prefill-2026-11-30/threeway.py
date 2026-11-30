# Issue #36: for decode rows that disagree with their prefill row, request the same prefix three ways on one boot:
# cold (flushed) twice, cache hit, and a fresh decode from the stream's prompt. Which two agree?
import json, math, sys
sys.path.insert(0, "/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference/scripts/eval")
import inkling2_loopcd_probe as P
base = "http://127.0.0.1:23334"
src = json.load(open(sys.argv[1])); out_path = sys.argv[2]
def tv(x, y):
    a = {t: math.exp(lp) for t, lp in x}; b = {t: math.exp(lp) for t, lp in y}
    return 0.5 * sum(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))
cands = []
for g in src["generations"]:
    if g["run"] != "single" or "prefill" not in g or "top" not in g: continue
    for j, (D, Pr) in enumerate(zip(g["top"], g["prefill"])):
        if D and Pr: cands.append((tv(D, Pr), g, j))
cands.sort(key=lambda c: -c[0])
picked = cands[:14] + cands[len(cands) // 2: len(cands) // 2 + 6]   # the worst rows and a few typical ones
rows = []
for t0, g, j in picked:
    prefix = g["prompt_ids"] + g["ids"][:j]
    P.post(base, "/flush_cache"); c1 = P.generate(base, prefix)["top"][0]
    h = P.generate(base, prefix); hit_cached = h["cached"]; h = h["top"][0]
    P.post(base, "/flush_cache"); c2 = P.generate(base, prefix)["top"][0]
    P.post(base, "/flush_cache"); d = P.generate(base, g["prompt_ids"], new_tokens=j + 1)
    same_path = d["ids"][:j] == g["ids"][:j]
    d2 = d["top"][j] if same_path and len(d["top"]) > j else None
    r = {"prompt": g["prompt"], "j": j, "prefix_tokens": len(prefix), "stored_decode_vs_prefill": round(t0, 3),
         "cold_vs_cold": round(tv(c1, c2), 4), "cold_vs_hit": round(tv(c1, h), 4), "hit_cached": hit_cached,
         "cold_vs_stored_prefill": round(tv(c1, g["prefill"][j]), 4), "cold_vs_stored_decode": round(tv(c1, g["top"][j]), 4),
         "fresh_decode_same_path": same_path,
         "fresh_decode_vs_stored_decode": None if d2 is None else round(tv(d2, g["top"][j]), 4),
         "fresh_decode_vs_cold": None if d2 is None else round(tv(d2, c1), 4)}
    rows.append(r); print(r, flush=True)
json.dump(rows, open(out_path, "w"), indent=1)
def mean(k): 
    v = [r[k] for r in rows if r[k] is not None]; return round(sum(v) / max(1, len(v)), 4)
print("MEANS", {k: mean(k) for k in ("stored_decode_vs_prefill", "cold_vs_cold", "cold_vs_hit", "cold_vs_stored_prefill", "cold_vs_stored_decode", "fresh_decode_vs_stored_decode", "fresh_decode_vs_cold")})
