"""Chi-squared homogeneity test per word position between two dist_text.py sample sets (plain vs no-draft tier).
Categories with a pooled count under 10 merge into 'other'; prints (chi2, dof) and the 5 % critical value."""
import json, sys
from collections import Counter

a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
CRIT = {1: 3.84, 2: 5.99, 3: 7.81, 4: 9.49, 5: 11.07, 6: 12.59, 7: 14.07, 8: 15.51, 9: 16.92, 10: 18.31,
        11: 19.68, 12: 21.03, 13: 22.36, 14: 23.68, 15: 25.0}
out = {}
for k in range(6):
    ca = Counter(" ".join(r[: k + 1]) for r in a)
    cb = Counter(" ".join(r[: k + 1]) for r in b)
    pooled = ca + cb
    keep = {w for w, n in pooled.items() if n >= 10}
    fold = lambda c: Counter({(w if w in keep else "other"): n for w, n in c.items()})
    ca, cb = fold(ca), fold(cb)
    cats = sorted(set(ca) | set(cb))
    na, nb = sum(ca.values()), sum(cb.values())
    chi2 = 0.0
    for w in cats:
        tot = ca[w] + cb[w]
        for c, n in ((ca, na), (cb, nb)):
            e = tot * n / (na + nb)
            chi2 += (c[w] - e) ** 2 / e if e else 0
    dof = len(cats) - 1
    out[f"prefix{k + 1}"] = [round(chi2, 1), dof]
    print(f"first {k + 1} words: chi2 {chi2:5.1f}, dof {dof}, 5 % critical {CRIT.get(dof, float('nan'))}, top {cb.most_common(2)}")
print("JSON", json.dumps(out))
