#!/usr/bin/env python3
"""Where one in-graph selection's time goes (it is also the whole cost of the dense-through-the-graph path):
CUDA-graph replays of growing prefixes of _mtp_draft_topk_select's op sequence, serving shapes, one GPU.
  PYTHONNOUSERSITE=1 python select_breakdown.py [--out select-breakdown.json]"""
import argparse
import json
import os

os.environ.update({"SGLANG_MTP_DRAFT_TOPK_PAGES": "256", "SGLANG_MTP_DRAFT_TOPK_RESELECT": "1",
                   "SGLANG_MTP_DRAFT_TOPK_DEBUG": "0"})
import torch  # noqa: E402

import unit_bench_select as ub  # noqa: E402
from sglang.srt.layers.attention import triton_backend as tb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
args = ap.parse_args()
gen = torch.Generator(device=ub.DEV).manual_seed(7)
K = ub.e5m2_pool(gen)
q = (torch.randn((1, ub.HQ, ub.D), generator=gen, device=ub.DEV) * 0.1).to(ub.BF16)
res = []
for pages in (64, 256, 512):
    os.environ["SGLANG_MTP_DRAFT_TOPK_PAGES"] = str(pages)
    be = ub.Stub(K)
    be.set_prefix(240763)
    assert be.mtp_draft_topk_init(ub.LAYER, K, 5)
    st = be._mtp_tk
    be.mtp_draft_topk_prepare(1, 240763, graph=True)
    kv_indptr, kv_indices = be.kv_indptr, be.cuda_graph_kv_indices

    def qmean():
        return q[0].view(st.hkv, q.shape[1] // st.hkv, st.d).float().mean(1).contiguous()

    def score():
        tb._mtp_page_score_kernel[(st.n_slots,)](st.pmin, st.pmax, qmean(), st.score, st.n_dev, st.hkv * st.d, BLOCK=st.block)

    def topk():
        score()
        return torch.topk(st.score, st.pages).indices

    def sort():
        return torch.sort(topk()).values

    def full():
        be.mtp_draft_step = 0
        be._mtp_draft_topk_select(q, kv_indptr, kv_indices, True)

    row = {"pages": pages}
    for name, fn in (("gqa_mean", qmean), ("+score_kernel", score), ("+topk", topk), ("+sort", sort), ("full_selection", full)):
        g = ub.make_graph(fn)
        row[name] = ub.time_graph(g, calls=2000, repeats=5)[0]
    res.append(row)
    print(json.dumps(row))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
