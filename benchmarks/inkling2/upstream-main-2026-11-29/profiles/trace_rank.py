"""Rank GPU kernels in a torch-profiler trace: per-step time and count by kernel name, plus GPU busy vs span."""
import gzip, json, sys, collections, re
path, steps = sys.argv[1], int(sys.argv[2])
ev = json.load(gzip.open(path) if path.endswith(".gz") else open(path))["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
k.sort(key=lambda e: e["ts"])
span = (k[-1]["ts"] + k[-1]["dur"] - k[0]["ts"]) / 1000
busy = sum(e["dur"] for e in k) / 1000
print(f"{len(k)} GPU events, span {span:.1f} ms, busy {busy:.1f} ms over {steps} steps -> {span/steps:.2f} ms/step span, {busy/steps:.2f} busy, {len(k)/steps:.0f} kernels/step")
def short(n):
    n = re.sub(r"<.*", "", n); n = re.sub(r"\(.*", "", n)
    return n[:70]
agg = collections.defaultdict(lambda: [0.0, 0])
for e in k:
    a = agg[short(e["name"])]; a[0] += e["dur"]; a[1] += 1
rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
print(f"{'kernel':72s} {'ms/step':>8s} {'n/step':>7s} {'us/each':>8s}")
for n, (d, c) in rows[:28]:
    print(f"{n:72s} {d/1000/steps:8.3f} {c/steps:7.1f} {d/c:8.1f}")
small = sum(d for n, (d, c) in rows if d / c < 6.0)
print(f"kernels averaging < 6 us: {small/1000/steps:.2f} ms/step, {sum(c for n,(d,c) in rows if d/c < 6.0)/steps:.0f} launches/step")
