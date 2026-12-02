#!/usr/bin/env python
"""Opcode histogram of the compiled stage-1 kernels: tree kernel vs the PV variants (shipped tile, captured shape)."""
import collections, json, re, sys
import pv_bench as pb
ts, vm, pk, torch = pb.ts, pb.vm, pb.pk, pb.torch

def ops(kernel):
    body = [l.strip() for l in kernel.asm["ptx"].split(".section")[0].splitlines()]
    body = [l for l in body if l and not l.startswith((".loc", ".file", "//", ".", "{", "}", "$", "(", ")")) and not l.endswith(":")]
    return collections.Counter(l.split()[0].rstrip(";") for l in body)

T = ts.Shape(pb.G, seed=1); T.set_prefix(240763)
with pb.KernelTap() as tap:
    ts.verify_prepare(T, ts.SHIPPED_VERIFY)
vk = next(iter(vm._VMLA_CACHE.values()))
tree = ops([k for n, k in tap.kernels if n == "_verify_mla_prefix_stage1"][0])
out = {"tree": dict(tree)}
for pv in (0, 1, 6, 7, 10, 13):
    o = ops(pb.pv_stage1(vk, T, pv))
    d = {k: [tree.get(k, 0), o.get(k, 0)] for k in sorted(set(tree) | set(o)) if tree.get(k, 0) != o.get(k, 0)}
    out[str(pv)] = dict(name=pk.PV_NAMES[pv], total=[sum(tree.values()), sum(o.values())], opcode_histogram_equals_tree=not d, differs=d)
    print(pv, pk.PV_NAMES[pv][:50], "total", sum(tree.values()), "->", sum(o.values()), "same histogram" if not d else json.dumps(d)[:900])
json.dump(out, open(sys.argv[1], "w"), indent=1)
