#!/usr/bin/env python3
"""Unit test + kernel-level timing of the draft-only top-pages read (SGLANG_MTP_DRAFT_TOPK_PAGES).

Runs the serving tree's own methods (TritonAttnBackend.mtp_draft_topk_init / _prepare /
_mtp_draft_topk_select / _debug_check, unbound, on a stub that carries only the attributes they read)
and the server's decode call (decode_attention_fwd with forward_decode's arguments) on tensors of the
captured serving shapes (../gemma4-31b-verify-tile-sweep-2026-12-01/README.md, "Captured call shapes"):
Q bf16 [1, 16, 512], K / V float8_e5m2 [284573, 2, 512], int64 slot table [262144], int32 indptr [2],
64 splits, fp32 att_out [1, 16, 64, 512].

Checks
  1. dense flag set: the 5-step graph (selection recorded, `where(dense, ...)`) gives bit-identical output
     to the plain dense call on every step;
  2. selection active: the keys handed to the kernel == independent reference (the method's own debug check)
     and the output == a float64 softmax over exactly those keys (to the kernel's e5m2 / bf16 level);
  3. incremental representatives == from-scratch after growing the prefix across page boundaries;
  4. timing of one draft cycle's 5 full-layer reads: dense vs top-pages (1 or 5 selections).

  source scripts/common.sh && activate_conda && setup_nvidia_env; unset CUDA_VISIBLE_DEVICES
  PYTHONNOUSERSITE=1 python unit_bench_select.py [--out unit-bench.json]
"""
import argparse
import json
import logging
import os
import statistics
import sys
import time
from types import SimpleNamespace

os.environ.update({
    "SGLANG_TRITON_DECODE_GROUPED_BLOCK_N": "64",
    "SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS": "8",
})

import torch  # noqa: E402

import sglang.kernels.ops.attention.decode_attention as dm  # noqa: E402
from sglang.srt.layers.attention import triton_backend as tb  # noqa: E402

DEV = "cuda:0"
BF16, E5M2 = torch.bfloat16, torch.float8_e5m2
POOL, HQ, HKV, D, CAP, SPLITS = 284573, 16, 2, 512, 262144, 64
LAYER = 59

logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def e5m2_pool(gen):
    buf = torch.empty((POOL, HKV, D), dtype=torch.uint8, device=DEV)
    for s in range(0, POOL, 32768):
        n = min(32768, POOL - s)
        buf[s : s + n] = torch.randn((n, HKV, D), generator=gen, device=DEV).to(E5M2).view(torch.uint8)
    return buf.view(E5M2)


class Stub:
    """The attributes the top-pages methods read on a TritonAttnBackend, nothing else."""

    for _n in ("mtp_draft_topk_init", "mtp_draft_topk_invalidate", "_mtp_draft_topk_reps",
               "mtp_draft_topk_prepare", "_mtp_draft_topk_select", "mtp_draft_topk_debug_check"):
        locals()[_n] = getattr(tb.TritonAttnBackend, _n)

    def __init__(self, K):
        self.is_draft_runner, self.dcp_size, self.use_mla, self.page_size = True, 1, False, 1
        self.max_context_len, self.device, self.num_head = CAP, DEV, HQ
        self.token_to_kv_pool = SimpleNamespace(get_key_buffer=lambda lid: K)
        self.cuda_graph_kv_indices = torch.zeros(CAP, dtype=torch.int64, device=DEV)
        self.kv_indptr = torch.zeros(2, dtype=torch.int32, device=DEV)
        self.forward_metadata = None
        self._mtp_tk = None
        self.mtp_draft_step = None

    def set_prefix(self, n):
        self.kv_indptr[1] = n
        self.cuda_graph_kv_indices.zero_()
        self.cuda_graph_kv_indices[:n] = torch.arange(1, n + 1, device=DEV, dtype=torch.int64)
        self.n = n


def decode(q, K, V, o, indptr, indices, bufs):
    dm.decode_attention_fwd(
        q, K, V, o, indptr, indices, bufs.att_out, bufs.att_lse, bufs.num_kv_splits, SPLITS,
        1, 1.0, 1.0,
        logit_cap=0.0, sinks=None, xai_temperature_len=-1, has_mla=False, use_pdl=False,
        page_size=1, score_mod=None, aux_tensors=None, enable_lean=False,
        lean_Mp=None, lean_Lp=None, lean_Op=None, lean_locks=None, uneven_batch=bufs.uneven,
    )


def make_graph(fn):
    fn(); fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_graph(g, calls=300, repeats=7):
    xs = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(calls):
            g.replay()
        torch.cuda.synchronize()
        xs.append((time.perf_counter() - t) / calls * 1e6)
    return round(statistics.median(xs), 1), round(min(xs), 1), round(max(xs), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gen = torch.Generator(device=DEV).manual_seed(1202)
    K, V = e5m2_pool(gen), e5m2_pool(gen)
    qs = [(torch.randn((1, HQ, D), generator=gen, device=DEV) * 0.1).to(BF16) for _ in range(5)]
    outs = [torch.zeros((1, HQ, D), dtype=BF16, device=DEV) for _ in range(5)]
    bufs = SimpleNamespace(
        att_out=torch.zeros((1, HQ, SPLITS, D), dtype=torch.float32, device=DEV),
        att_lse=torch.zeros((1, HQ, SPLITS), dtype=torch.float32, device=DEV),
        num_kv_splits=torch.full((1,), SPLITS, dtype=torch.int32, device=DEV),
        uneven=torch.zeros(1, dtype=torch.int32, device=DEV),
    )
    print("serving-shape tensors:", "Q", qs[0].dtype, tuple(qs[0].shape), "| K", K.dtype, tuple(K.shape),
          "| slot table", torch.int64, CAP, "| att_out", tuple(bufs.att_out.shape))
    res = {"shapes": dict(pool=POOL, hq=HQ, hkv=HKV, d=D, cap=CAP, splits=SPLITS), "rows": [], "checks": []}
    ok_all = True

    def check(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        res["checks"].append(dict(name=name, ok=bool(ok), detail=detail))
        print(("PASS " if ok else "FAIL ") + name + (" -- " + detail if detail else ""))

    for depth in (240763, 131072):
        for pages, resel in ((256, 1), (64, 1), (512, 1), (256, 5)):
            os.environ["SGLANG_MTP_DRAFT_TOPK_PAGES"] = str(pages)
            os.environ["SGLANG_MTP_DRAFT_TOPK_RESELECT"] = str(resel)
            os.environ["SGLANG_MTP_DRAFT_TOPK_DEBUG"] = "0"
            be = Stub(K)
            be.set_prefix(depth)
            assert be.mtp_draft_topk_init(LAYER, K, 5)
            st = be._mtp_tk

            def dense_cycle():
                for s in range(5):
                    decode(qs[s], K, V, outs[s], be.kv_indptr, be.cuda_graph_kv_indices, bufs)

            def tk_cycle():
                for s in range(5):
                    be.mtp_draft_step = s
                    ip, ix = be._mtp_draft_topk_select(qs[s], be.kv_indptr, be.cuda_graph_kv_indices, True)
                    decode(qs[s], K, V, outs[s], ip, ix, bufs)
                be.mtp_draft_step = None

            # capture as the server does: dense flag set (seq len 1 at capture), selection recorded
            be.kv_indptr[1] = 1
            be.mtp_draft_topk_prepare(1, 1, graph=True)
            g_tk = make_graph(tk_cycle)
            be.kv_indptr[1] = depth
            g_dense = make_graph(dense_cycle)

            # 1. dense flag forced on a long prefix -> bit-identical to the plain dense read
            st.min_keys_saved, st.min_keys = st.min_keys, 10**9
            be.mtp_draft_topk_prepare(1, depth, graph=True)
            g_dense.replay(); torch.cuda.synchronize()
            ref = [o.clone() for o in outs]
            for o in outs:
                o.zero_()
            g_tk.replay(); torch.cuda.synchronize()
            same = all(torch.equal(a, b) for a, b in zip(ref, outs))
            check(f"depth {depth} pages {pages} resel {resel}: dense flag == plain dense read (bitwise, 5 steps)", same)
            st.min_keys = st.min_keys_saved

            # 2. selection active
            be.mtp_draft_topk_invalidate()
            be.mtp_draft_topk_prepare(1, depth, graph=True)
            g_tk.replay(); torch.cuda.synchronize()
            eff_len = int(st.eff_indptr[1])
            exp_len = pages * st.page + depth - (depth // st.page) * st.page
            check(f"depth {depth} pages {pages} resel {resel}: effective length", eff_len == exp_len, f"{eff_len} vs {exp_len}")
            # float64 softmax over exactly the keys in the effective buffer vs the kernel's last-step output
            sel = st.eff_indices[:eff_len]
            g = HQ // HKV
            o64 = torch.zeros((HQ, D), dtype=torch.float64, device=DEV)
            for h in range(HKV):
                Kh = K[sel, h].to(torch.float32).to(torch.float64)
                Vh = V[sel, h].to(torch.float32).to(torch.float64)
                qh = qs[4][0, h * g : (h + 1) * g].to(torch.float64)
                o64[h * g : (h + 1) * g] = torch.softmax(qh @ Kh.T, dim=-1) @ Vh
            if resel == 5:  # the buffer holds step 4's own selection
                rel = float((outs[4][0].double() - o64).norm() / o64.norm())
                check(f"depth {depth} pages {pages} resel 5: kernel output == fp64 softmax over the selected keys", rel < 5e-3, f"rel-L2 {rel:.2e}")
            else:  # step 4 reused step 0's keys: same key set, q of step 4
                rel = float((outs[4][0].double() - o64).norm() / o64.norm())
                check(f"depth {depth} pages {pages} resel 1: step 4 reuses step 0's keys (fp64 softmax over them)", rel < 5e-3, f"rel-L2 {rel:.2e}")

            # timing
            t_dense = time_graph(g_dense)
            t_tk = time_graph(g_tk)
            row = dict(depth=depth, pages=pages, page=st.page, reselect=resel, keys_read=eff_len,
                       dense_cycle_us=t_dense, toppages_cycle_us=t_tk,
                       saved_us_per_cycle=round(t_dense[0] - t_tk[0], 1))
            res["rows"].append(row)
            print(json.dumps(row))
            del g_tk, g_dense, be
            torch.cuda.empty_cache()

    # 2b / 3. the method's own independent reference check, eager, with incremental growth across pages
    os.environ.update({"SGLANG_MTP_DRAFT_TOPK_PAGES": "256", "SGLANG_MTP_DRAFT_TOPK_RESELECT": "1",
                       "SGLANG_MTP_DRAFT_TOPK_DEBUG": "1"})
    be = Stub(K)
    assert be.mtp_draft_topk_init(LAYER, K, 5)
    st = be._mtp_tk

    class Grab(logging.Handler):
        lines = []

        def emit(self, r):
            Grab.lines.append(r.getMessage())

    tb.logger.addHandler(Grab())
    depth = 200000
    for it in range(60):
        depth += 1 + (it * 7) % 6  # 1..6 accepted tokens a cycle, crosses several page boundaries
        be.set_prefix(depth)
        be.forward_metadata = SimpleNamespace(kv_indices=be.cuda_graph_kv_indices[:depth].clone())
        be.mtp_draft_topk_prepare(1, depth, graph=False)
        for s in range(5):
            be.mtp_draft_step = s
            ip, ix = be._mtp_draft_topk_select(qs[s], be.kv_indptr, be.forward_metadata.kv_indices, False)
            decode(qs[s], K, V, outs[s], ip, ix, bufs)
        be.mtp_draft_step = None
        st.dbg_calls = 0  # check every cycle here
        be.mtp_draft_topk_debug_check("unit eager")
    dbg = [l for l in Grab.lines if "debug]" in l]
    good = [l for l in dbg if "exact match with the independent reference: True" in l and "representatives == from-scratch: True" in l
            and "whole pages only: True" in l and "first page read: True" in l and "last complete page read: True" in l
            and "read exactly: True" in l]
    check("eager, 60 cycles growing 200000 -> %d keys: keys handed to the kernel == independent reference, "
          "incremental representatives == from-scratch" % depth, len(dbg) == 60 and len(good) == 60,
          f"{len(good)}/{len(dbg)} cycles; rebuilds {st.rebuilds}")
    print(dbg[-1])
    res["ok"] = ok_all
    print("ALL PASS" if ok_all else "SOME FAILED")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
