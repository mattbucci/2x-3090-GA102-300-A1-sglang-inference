#!/usr/bin/env python
"""Part 3: is there time to win by not loading (most of) V in the gemma4-31b full-attention reads?

Reuses the replay harness of ../gemma4-31b-verify-tile-sweep-2026-12-01/tile_sweep.py (same captured
shapes, dtypes, strides, slot table, CUDA-graph timing) and adds a copy of the target-verify stage-1
kernel (`_verify_mla_prefix_stage1`, serving tree /data/sglang-rebase-v0523, read-only) with one extra
constexpr, MODE:

  0  stock (copy of the tree kernel; control against the tree kernel itself)
  1  no V load at all, P.V replaced by P.K^T                      -- WRONG output, timing only: upper bound
  2  hybrid "where":  V loaded on the 128 rotated dims only (masked load), the other 384 dims of the
     P.V operand taken from the K tile; one multiply by 1/w after the loop
  3  hybrid "split":  a [N,128] gather of the rotated V dims + a second 128-wide dot; P.K^T over all 512
     dims, rotated columns overwritten at the store; one multiply by 1/w after the loop
  4  no P.V at all (QK + softmax only)                            -- WRONG output, timing only
  5  only the 128-wide rotated V load + dot (no P.K^T)            -- WRONG output, timing only
  7  stock, but every V read lands in 64 hot rows                 -- WRONG output, timing only: the V
     memory traffic is gone, every instruction of the stock kernel is still executed
  8  V operand = a second load of K in V's [N,512] layout (cache hit), no V read at all
                                                                  -- WRONG output, timing only: upper bound
                                                                     that fits the shipped tile
  9  hybrid "re-read": one [N,512] load whose 128 rotated columns come from V and whose other 384
     come from the K rows just read (pointer select); one multiply by 1/w after the loop
 11  no V load, P.V replaced by the transposed accumulate acc^T += K . P^T, K being the [512,N] tile the QK
     dot already holds (left operand this time)                   -- WRONG output, timing only: upper bound
 12  hybrid "transposed": mode 11 on all 512 dims + the [N,128] rotated V gather and 128-wide dot of
     mode 3, rotated columns overwritten at the store; one multiply by 1/w after the loop
 10  hybrid "two loads": a masked [N,512] V load (128 rotated columns) + a full [N,512] cached re-read of
     the K rows, merged with where(); one multiply by 1/w after the loop

Modes 1-3 keep the K tile alive across both tensor-core dots (K and K^T are two shared-memory operands);
modes 8/9 trade that for a second, cached, read of the K bytes.

The pool is synthetic but built the way the server builds it on a k_eq_v layer: n ~ N(0,1),
V = e5m2(bf16(n)), K = e5m2(bf16(c * n)) on the 384 unrotated dims (c = the layer's scalar k_norm weight),
independent values on the 128 rotated dims. Modes 2/3 are checked against a float64 reference that uses
the derived V; mode 0 against the stock reference.

Also times the draft / plain-decode kernel (`_fwd_grouped_kernel_stage1`) stock vs its existing
HAS_MLA=True path (v = trans(k): no V load) as the same upper bound for that kernel.

One GPU, nothing else running.  TRITON_CACHE_DIR on a tmpfs.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gemma4-31b-verify-tile-sweep-2026-12-01"))
import tile_sweep as ts  # noqa: E402  (sets the preset env, imports the tree's kernel modules)

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.runtime.errors import OutOfResources  # noqa: E402

vm, dm = ts.vm, ts.dm
DEV, BF16, E5M2 = ts.DEV, ts.BF16, ts.E5M2
G, L_ROWS = ts.G, ts.L_ROWS
D = G["d"]
ROT_HALF = 64  # Gemma4RotaryEmbedding: rotated dims [0,64) and [256,320) of 512
C_KNORM = 0.06005859375  # layer 59 k_norm weight (uniform over the 512 dims; weights.json)


def rot_mask_512():
    d = torch.arange(D, device=DEV)
    return (d < ROT_HALF) | ((d >= D // 2) & (d < D // 2 + ROT_HALF))


@triton.jit
def _vk_stage1(
    Q, K_Buffer, V_Buffer, W_Inv, KV_DELTA,
    sm_scale, k_scale, v_scale,
    qo_indptr, kv_indptr, kv_indices,
    Att_Out, Att_Lse, num_splits,
    stride_qbs, stride_qh, stride_buf_kbs, stride_buf_vbs, stride_buf_kh, stride_buf_vh,
    stride_ob, stride_oh, stride_os, stride_ol, stride_lb, stride_lh, stride_ls,
    H_Q: tl.constexpr, L_EXT: tl.constexpr, BLOCK_H: tl.constexpr, KV_GROUP_NUM: tl.constexpr,
    NOPE_DIM: tl.constexpr, V_HEAD_DIM: tl.constexpr, BLOCK_DNOPE: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr, MODE: tl.constexpr, ROT: tl.constexpr, BLOCK_ROT: tl.constexpr,
):
    # copy of _verify_mla_prefix_stage1 for HAS_KV_HEADS=True, PE_DIM=0, UPCAST_K=True, SLIDING_WINDOW_SIZE=0
    cur_batch = tl.program_id(0)
    head_block = tl.program_id(1)
    CDT: tl.constexpr = Q.dtype.element_ty
    split_kv_id = tl.program_id(2)
    R: tl.constexpr = BLOCK_H * L_EXT
    HALF: tl.constexpr = V_HEAD_DIM // 2

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    active = tl.maximum(1, tl.minimum(num_splits, cur_batch_seq_len // BLOCK_N))

    if split_kv_id < active:
        head_start = head_block * BLOCK_H
        offs_h = head_start + tl.arange(0, BLOCK_H)
        kv_head_off_k = (head_start // KV_GROUP_NUM) * stride_buf_kh
        kv_head_off_v = (head_start // KV_GROUP_NUM) * stride_buf_vh
        offs_l = tl.arange(0, L_EXT)
        offs_dn = tl.arange(0, BLOCK_DNOPE)
        offs_dv = tl.arange(0, BLOCK_DV)
        offs_r = tl.arange(0, BLOCK_ROT)
        # the rotated dims as a mask over [0, 512) and as a 128-long gather list
        rot = (offs_dv < ROT) | ((offs_dv >= HALF) & (offs_dv < HALF + ROT))
        rot_dim = tl.where(offs_r < ROT, offs_r, offs_r - ROT + HALF)

        cur_q_start = tl.load(qo_indptr + cur_batch)
        l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
        row_mask = tl.reshape((offs_h[:, None] < H_Q) & (offs_l[None, :] < l_ext), (R,))

        kv_len_per_split = cur_batch_seq_len // active
        split_start = kv_len_per_split * split_kv_id
        split_end = tl.where(split_kv_id == active - 1, cur_batch_seq_len, split_start + kv_len_per_split)

        q_row = tl.reshape((cur_q_start + offs_l)[None, :] * stride_qbs + offs_h[:, None] * stride_qh, (R,))
        q_nope = tl.load(
            Q + q_row[:, None] + offs_dn[None, :],
            mask=row_mask[:, None] & (offs_dn[None, :] < NOPE_DIM),
            other=0.0,
        ).to(CDT)

        e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, BLOCK_DV], dtype=tl.float32)
        if MODE == 3 or MODE == 5 or MODE == 12:
            acc_rot = tl.zeros([R, BLOCK_ROT], dtype=tl.float32)
        if MODE == 11 or MODE == 12:
            acc_t = tl.zeros([BLOCK_DV, R], dtype=tl.float32)  # acc transposed: K stays the [512, N] tile

        for start_n in tl.range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < split_end
            kv_loc = tl.load(kv_indices + cur_batch_kv_start_idx + offs_n, mask=n_mask, other=0)
            base = kv_loc[None, :] * stride_buf_kbs + kv_head_off_k
            k_nope = tl.load(
                K_Buffer + base + offs_dn[:, None],
                mask=(offs_dn[:, None] < NOPE_DIM) & n_mask[None, :],
                other=0.0,
            ).to(CDT)
            qk = tl.dot(q_nope, k_nope)
            qk *= sm_scale * k_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            # the P.V operand, loaded before the softmax arithmetic as in the tree kernel
            v_off = kv_loc[:, None] * stride_buf_vbs + kv_head_off_v
            if MODE == 0:
                v = tl.load(
                    V_Buffer + v_off + offs_dv[None, :],
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
            elif MODE == 1:
                v = tl.trans(k_nope)
            elif MODE == 2:
                v_r = tl.load(V_Buffer + v_off + offs_dv[None, :], mask=n_mask[:, None] & rot[None, :], other=0.0).to(CDT)
                v = tl.where(rot[None, :], v_r, tl.trans(k_nope))
            elif MODE == 3:
                v_r = tl.load(
                    V_Buffer + v_off + rot_dim[None, :], mask=n_mask[:, None] & (offs_r[None, :] < 2 * ROT), other=0.0
                ).to(CDT)
                v = tl.trans(k_nope)
            elif MODE == 5 or MODE == 12:
                v_r = tl.load(
                    V_Buffer + v_off + rot_dim[None, :], mask=n_mask[:, None] & (offs_r[None, :] < 2 * ROT), other=0.0
                ).to(CDT)
            elif MODE == 7:
                hot = (offs_n % 64) + 1
                v = tl.load(
                    V_Buffer + hot[:, None] * stride_buf_vbs + kv_head_off_v + offs_dv[None, :],
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
            elif MODE == 8:
                # K_Buffer and V_Buffer are separate allocations with the same strides and 1-byte elements:
                # V_Buffer + KV_DELTA addresses the K row of the same slot.
                v = tl.load(
                    V_Buffer + v_off + offs_dv[None, :] + KV_DELTA,
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
            elif MODE == 9:
                sel = tl.where(rot, 0, KV_DELTA)
                v = tl.load(
                    V_Buffer + v_off + offs_dv[None, :] + sel[None, :],
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
            elif MODE == 10:
                v_r = tl.load(V_Buffer + v_off + offs_dv[None, :], mask=n_mask[:, None] & rot[None, :], other=0.0).to(CDT)
                v_k = tl.load(
                    V_Buffer + v_off + offs_dv[None, :] + KV_DELTA,
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
                v = tl.where(rot[None, :], v_r, v_k)

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc *= re_scale[:, None]
            if MODE == 11 or MODE == 12:
                acc_t *= re_scale[None, :]
                acc_t += tl.dot(k_nope, tl.trans(p).to(CDT))
            elif MODE != 4 and MODE != 5:
                acc += tl.dot(p.to(v.dtype), v)
            if MODE == 3 or MODE == 5 or MODE == 12:
                acc_rot *= re_scale[:, None]
                acc_rot += tl.dot(p.to(v_r.dtype), v_r)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        if MODE == 11 or MODE == 12:
            acc = tl.trans(acc_t)
        acc *= v_scale
        if MODE == 2 or MODE == 3 or MODE == 9 or MODE == 10 or MODE == 12:
            # one multiply per output element: 1/w on the dims taken from K, 1.0 on the rotated ones
            w_inv = tl.load(W_Inv + offs_dv, mask=offs_dv < V_HEAD_DIM, other=1.0)
            acc *= w_inv[None, :]
        o_row = tl.reshape(
            cur_batch * stride_ob + offs_h[:, None] * stride_oh + split_kv_id * stride_os + offs_l[None, :] * stride_ol,
            (R,),
        )
        tl.store(
            Att_Out + o_row[:, None] + offs_dv[None, :],
            (acc / e_sum[:, None]).to(Att_Out.dtype.element_ty),
            mask=row_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        )
        if MODE == 3 or MODE == 5 or MODE == 12:
            tl.store(
                Att_Out + o_row[:, None] + rot_dim[None, :],
                (acc_rot * v_scale / e_sum[:, None]).to(Att_Out.dtype.element_ty),
                mask=row_mask[:, None] & (offs_r[None, :] < 2 * ROT),
            )
        lse_row = tl.reshape(
            cur_batch * stride_lb + offs_h[:, None] * stride_lh + split_kv_id * stride_ls + offs_l[None, :], (R,)
        )
        tl.store(Att_Lse + lse_row, e_max + tl.log(e_sum), mask=row_mask)


MODE_NAMES = {
    0: "copy of stock",
    1: "no V load, P.K^T (upper bound, wrong output)",
    2: "hybrid where: masked 128-dim V load + K^T, x 1/w",
    3: "hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w",
    4: "no P.V at all (QK + softmax only, wrong output)",
    5: "128-dim V gather + 128-wide dot only (wrong output)",
    7: "stock with V reads confined to 64 hot rows (no V traffic, wrong output)",
    8: "no V read: V operand = second (cached) K load (upper bound, wrong output)",
    9: "hybrid re-read: 128 dims from V, 384 from the K rows, x 1/w",
    10: "hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w",
    11: "no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output)",
    12: "hybrid transposed: acc^T += K . P^T, [N,128] V gather + 128-wide dot, x 1/w",
}
DERIVED_MODES = (2, 3, 9, 10, 12)
# (block_h, block_n, warps) at num_stages 1 -> modes of the prototype kernel timed on that tile.
# 8x64x8 is the shipped tile; the trans(K) modes need K and K^T in shared memory at once and only fit 32 keys.
# The transposed modes on the 4-head tiles run 17-117 ms a call (kernel-timing-transposed-smoke.json, 100 calls x 3)
# and are left out of the full pass: 4x32x4 mode 12, 4x64x8 modes 11 and 12.
TILE_PLAN = [
    ((8, 64, 8), [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]),
    ((8, 32, 8), [0, 1, 2, 3, 8, 10, 11, 12]),
    ((4, 32, 4), [0, 1, 2, 3, 10, 11]),
    ((4, 64, 8), [0, 8, 10]),
]


def vk_stage1(vk, T, w_inv, mode, tile=None):
    """VerifyMLA._run_prefix_kernel's launch, on the prototype kernel."""
    num_splits = vk._num_splits(1)
    q, K, V = T.q_ver, T.K, T.V
    _vk_stage1[(1, vk.n_head_blocks, num_splits)](
        q, K, V, w_inv, K.data_ptr() - V.data_ptr(), 1.0, 1.0, 1.0, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver,
        vk.att_out, vk.att_lse, num_splits,
        q.stride(0), q.stride(1), K.stride(0), V.stride(0), K.stride(1), V.stride(1),
        vk.att_out.stride(0), vk.att_out.stride(1), vk.att_out.stride(2), vk.att_out.stride(3),
        vk.att_lse.stride(0), vk.att_lse.stride(1), vk.att_lse.stride(2),
        H_Q=vk.h_q, L_EXT=vk.l_pad, BLOCK_H=vk.block_h, KV_GROUP_NUM=vk.kv_group_num,
        NOPE_DIM=vk.nope_dim, V_HEAD_DIM=vk.v_head_dim, BLOCK_DNOPE=D, BLOCK_DV=D, BLOCK_N=vk.block_n,
        MODE=mode, ROT=ROT_HALF, BLOCK_ROT=2 * ROT_HALF,
        num_warps=vk.num_warps, num_stages=vm._STAGE1_NUM_STAGES,
    )


def vk_full(vk, T, w_inv, mode):
    vk_stage1(vk, T, w_inv, mode)
    vk._run_combine_kernel(1, vk._num_splits(1), T.q_ver, T.k_ext, T.v_ext, T.o_ver, T.qo_indptr,
                           T.kv_indptr_ver, 1.0, is_causal=True, sinks=None)


def build_k_eq_v_pool(T, c, seed):
    """Overwrite the harness's independent random K / V with a k_eq_v-consistent pair."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rot = rot_mask_512()
    Ku8, Vu8 = T.K.view(torch.uint8), T.V.view(torch.uint8)
    step = 32768
    for s in range(0, G["pool"], step):
        m = min(step, G["pool"] - s)
        n = torch.randn((m, G["h_kv"], D), generator=gen, device=DEV).to(BF16)
        Vu8[s : s + m] = n.to(E5M2).view(torch.uint8)
        k = (n.float() * c).to(BF16)  # the fused norm kernel: fp32 multiply, bf16 store
        k_rot = (torch.randn((m, G["h_kv"], D), generator=gen, device=DEV) * c).to(BF16)
        k = torch.where(rot, k_rot, k)
        Ku8[s : s + m] = k.to(E5M2).view(torch.uint8)
    # queries sized so the logits keep the harness's spread (std ~2.3) with K ~ c * N(0,1)
    T.qkv.copy_((torch.randn(T.qkv.shape, generator=gen, device=DEV) * (0.1 / c)).to(BF16))
    T.q_dec.copy_((torch.randn(T.q_dec.shape, generator=gen, device=DEV) * (0.1 / c)).to(BF16))
    # the draft rows' own K is on K's scale too (v_ext stays unit-RMS)
    T.k_ext.copy_((T.k_ext.float() * c).to(BF16))


def verify_ref(T, v_derived_c=None):
    """float64 reference (ts.verify_ref), optionally with V derived from K on the unrotated dims."""
    d, h_kv, h_q = D, G["h_kv"], G["h_q"]
    g = h_q // h_kv
    rot = rot_mask_512()
    out = torch.zeros((L_ROWS, h_q, d), dtype=torch.float64, device=DEV)
    causal = torch.tril(torch.ones((L_ROWS, L_ROWS), dtype=torch.bool, device=DEV))
    for h in range(h_kv):
        Kh = T.K[T.slots, h].to(torch.float32).to(torch.float64)
        Vh = T.V[T.slots, h].to(torch.float32).to(torch.float64)
        if v_derived_c is not None:
            Vh = torch.where(rot, Vh, Kh / v_derived_c)
        q = T.q_ver[:, h * g : (h + 1) * g].to(torch.float64)
        lp = torch.einsum("lhd,nd->lhn", q, Kh)
        ke, ve = T.k_ext[:, h].to(torch.float64), T.v_ext[:, h].to(torch.float64)
        le = torch.einsum("lhd,jd->lhj", q, ke).masked_fill(~causal[:, None, :], float("-inf"))
        p = torch.softmax(torch.cat([lp, le], dim=-1), dim=-1)
        out[:, h * g : (h + 1) * g] = p[..., : T.n] @ Vh + p[..., T.n :] @ ve
        del Kh, Vh, lp, p
    return out


def rel_l2(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def decode_stage1(T, bufs, cfg, has_mla):
    """ts.decode_stage1_direct with the kernel's existing HAS_MLA switch (v = trans(k), no V load)."""
    q, K, V = T.q_dec, T.K, T.V
    d, h_q, h_kv = D, G["h_q"], G["h_kv"]
    g = h_q // h_kv
    head_tiles = triton.cdiv(h_q, min(cfg["block_h"], g))
    ks, kh, kp, kt = dm._extract_kv_strides(K, 1)
    vs, vh, vp, vt = dm._extract_kv_strides(V, 1)
    dm._fwd_grouped_kernel_stage1[(1, head_tiles, bufs.splits)](
        q, K, V, 1.0, T.kv_indptr_dec, T.kv_indices_dec, bufs.att_out, bufs.att_lse, bufs.num_kv_splits,
        q.stride(0), q.stride(1), ks, kh, vs, vh, kp, kt, vp, vt,
        bufs.att_out.stride(0), bufs.att_out.stride(1), bufs.att_out.stride(2),
        kv_group_num=g, q_head_num=h_q, BLOCK_DMODEL=d, BLOCK_DPE=0, BLOCK_DV=d,
        BLOCK_N=cfg["block_n"], BLOCK_H=cfg["block_h"], MIN_BLOCK_KV=dm._MIN_BLOCK_KV,
        logit_cap=0.0, xai_temperature_len=-1, num_warps=cfg["warps"], num_stages=cfg["stages"],
        Lk=d, Lv=d, HAS_MLA=has_mla, USE_PDL=False, IS_GFX1250=dm._is_gfx1250 or dm._FP32_SOFTMAX_PV,
        PAGE_SIZE=1, SCORE_MOD=None, Aux0=None, aux0_stride_t=0, aux0_stride_h=0, aux0_len=0,
        forced_kv_splits=0, USE_FORCED=False, uneven_batch=T.uneven, ROTATE_BATCH=False,
    )


def decode_full(T, bufs, cfg, has_mla):
    decode_stage1(T, bufs, cfg, has_mla)
    dm._decode_softmax_reducev_fwd(bufs.att_out, bufs.att_lse, T.q_dec, T.o_dec, 1.0, T.V, T.kv_indptr_dec,
                                   bufs.num_kv_splits, bufs.splits, None, use_pdl=False, forced_kv_splits=0)


def time_rows(live, calls, repeats, per_graph):
    """Round-robin timing of prepared graphs (ts.run_set's loop)."""
    for e in live:
        e["s"], e["s1"] = [], []
    for rep in range(repeats):
        order = live if rep % 2 == 0 else live[::-1]
        for e in order:
            e["s"].append(ts.time_graph(e["g"], calls, per_graph))
            e["s1"].append(ts.time_graph(e["g1"], calls, per_graph))
    for e in live:
        e["row"]["calls_per_repeat"] = calls
        e["row"]["full_call"] = ts.summarize(e["s"])
        e["row"]["stage1_only"] = ts.summarize(e["s1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--depths", type=int, nargs="+", default=[240763, 32731])
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--c", type=float, default=C_KNORM)
    args = ap.parse_args()
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    assert vm._ENV_TILE == (8, 64, 8) and vm.MAX_N_SPLITS == 40 and vm._STAGE1_NUM_STAGES == 1
    res = dict(meta=dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        triton=triton.__version__, sglang_tree=os.path.dirname(os.path.dirname(vm.__file__)),
        calls=args.calls, repeats=args.repeats, depths=args.depths, c_knorm=args.c, rot_half=ROT_HALF,
        shipped_verify=ts.SHIPPED_VERIFY, shipped_decode=ts.SHIPPED_DECODE, modes=MODE_NAMES, tile_plan=[[list(t), m] for t, m in TILE_PLAN],
        gpu_state_start=ts.gpu_state(),
        timing="torch CUDA graph of the call replayed `calls` times between synchronizes; `repeats` repeats "
               "round-robin over the variants; us per call (median, min, max)",
    ), verify={}, decode={})

    def save():
        res["meta"]["gpu_state_end"] = ts.gpu_state()
        res["meta"]["elapsed_s"] = round(time.time() - t0, 1)
        json.dump(res, open(args.out, "w"), indent=1)

    T = ts.Shape(G, seed=1)
    build_k_eq_v_pool(T, args.c, seed=11)
    rot = rot_mask_512()
    w_inv = torch.where(rot, torch.ones(D, device=DEV), torch.full((D,), 1.0 / args.c, device=DEV)).to(torch.float32)
    log("pool built (k_eq_v-consistent)")

    for depth in args.depths:
        T.set_prefix(depth)
        per_graph = 1 if depth > 100000 else 4
        calls = args.calls if depth > 100000 else args.calls * 4
        ref_stock = verify_ref(T)
        ref_derived = verify_ref(T, v_derived_c=args.c)
        res["meta"].setdefault("ref_derived_vs_ref_stock_rel_l2", {})[str(depth)] = rel_l2(ref_derived, ref_stock)
        ts.verify_configure(ts.SHIPPED_VERIFY)
        ts.verify_call(T)  # the server's entry point on the shipped tile
        torch.cuda.synchronize()
        ship_o = T.o_ver.clone()
        rows, live = [], []
        for tile, modes in TILE_PLAN:
            cfg = dict(block_h=tile[0], block_n=tile[1], warps=tile[2], stages=1, max_splits=40)
            tname = f"{tile[0]}x{tile[1]}x{tile[2]}"
            try:
                ts.verify_prepare(T, cfg)  # clears the cache, builds the VerifyMLA object of this tile
            except Exception as e:
                rows.append(dict(variant="tree kernel", tile=tname, error=type(e).__name__ + ": " + str(e)[:160]))
                continue
            vk = next(iter(vm._VMLA_CACHE.values()))
            tree_o = T.o_ver.clone()

            def fn_tree(T=T, vk=vk):
                vk(T.q_ver, T.k_ext, T.v_ext, T.K, T.V, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver, 1,
                   o_out=T.o_ver, k_scale=1.0, v_scale=1.0, is_causal=True, sinks=None, sliding_window_size=0)

            def fn1_tree(T=T, vk=vk):
                vk._run_prefix_kernel(1, vk._num_splits(1), T.q_ver, T.K, T.V, T.qo_indptr, T.kv_indptr_ver,
                                      T.kv_indices_ver, 1, 1.0, 1.0, sliding_window_size=0)

            row = dict(variant="tree kernel" + (" (shipped)" if tile == (8, 64, 8) else ""), tile=tname, mode=None,
                       n_keys=depth, rel_l2_vs_shipped=rel_l2(tree_o, ship_o),
                       rel_l2_vs_stock_fp64=rel_l2(tree_o, ref_stock), rel_l2_vs_derived_fp64=rel_l2(tree_o, ref_derived))
            live.append(dict(row=row, g=ts.make_graph(fn_tree, per_graph), g1=ts.make_graph(fn1_tree, per_graph),
                             keep=(fn_tree, fn1_tree, vk), eager=tree_o))
            rows.append(row)
            log(f"depth {depth} tile {tname}: tree kernel ok, rel-L2 vs fp64 stock {row['rel_l2_vs_stock_fp64']:.2e}")

            for mode in modes:
                row = dict(variant=MODE_NAMES[mode], tile=tname, mode=mode, n_keys=depth)
                try:
                    tc = time.time()
                    vk_full(vk, T, w_inv, mode)
                    torch.cuda.synchronize()
                    row["compile_s"] = round(time.time() - tc, 1)
                    o = T.o_ver.clone()
                    row.update(
                        finite=bool(torch.isfinite(o.float()).all()),
                        output_is_valid=mode in (0,) + DERIVED_MODES,
                        max_abs_vs_shipped=float((o.float() - ship_o.float()).abs().max()),
                        rel_l2_vs_shipped=rel_l2(o, ship_o),
                        rel_l2_vs_stock_fp64=rel_l2(o, ref_stock),
                        rel_l2_vs_derived_fp64=rel_l2(o, ref_derived),
                        bit_identical_to_tree_kernel_same_tile=bool(torch.equal(o, tree_o)),
                    )

                    def fn(T=T, vk=vk, mode=mode):
                        vk_full(vk, T, w_inv, mode)

                    def fn1(T=T, vk=vk, mode=mode):
                        vk_stage1(vk, T, w_inv, mode)

                    g = ts.make_graph(fn, per_graph)
                    g1 = ts.make_graph(fn1, per_graph)
                    T.o_ver.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    row["graph_replay_equals_eager"] = bool(torch.equal(T.o_ver, o))
                    live.append(dict(row=row, g=g, g1=g1, keep=(fn, fn1, vk), eager=o))
                except OutOfResources as e:
                    row["error"] = "OutOfResources: " + str(e)[:160]
                except Exception as e:
                    row["error"] = type(e).__name__ + ": " + str(e).replace("\n", " ")[:300]
                rows.append(row)
                log(f"depth {depth} tile {tname}: mode {mode} -> " + (row.get("error") or
                    f"ok compile {row['compile_s']}s rel-L2 vs shipped {row['rel_l2_vs_shipped']:.2e} "
                    f"vs fp64 stock {row['rel_l2_vs_stock_fp64']:.2e} vs fp64 derived {row['rel_l2_vs_derived_fp64']:.2e}"))
        time_rows(live, calls, args.repeats, per_graph)
        for r in rows:
            if "full_call" in r:
                log(f"  {r['tile']:9s} {r['variant'][:66]:66s} full {r['full_call']['median_us']:8.1f} us "
                    f"({r['full_call']['min_us']:.0f}-{r['full_call']['max_us']:.0f})  stage1 {r['stage1_only']['median_us']:8.1f}")
        res["verify"][str(depth)] = rows
        save()
        del live
        torch.cuda.empty_cache()

        # draft / plain-decode kernel: stock vs HAS_MLA (v = trans(k))
        rows, live = [], []
        for cfg in (dict(ts.SHIPPED_DECODE), dict(ts.SHIPPED_DECODE, splits=40)):
            bufs = ts.DecodeBufs(T, cfg["splits"])
            for has_mla in (False, True):
                row = dict(variant=("no V load, v = trans(k) (HAS_MLA path; wrong output)" if has_mla else "stock"),
                           cfg=cfg, has_mla=has_mla, n_keys=depth)
                try:
                    decode_full(T, bufs, cfg, has_mla)
                    torch.cuda.synchronize()
                    o = T.o_dec.clone()
                    row["finite"] = bool(torch.isfinite(o.float()).all())

                    def fn(T=T, bufs=bufs, cfg=cfg, has_mla=has_mla):
                        decode_full(T, bufs, cfg, has_mla)

                    def fn1(T=T, bufs=bufs, cfg=cfg, has_mla=has_mla):
                        decode_stage1(T, bufs, cfg, has_mla)

                    live.append(dict(row=row, g=ts.make_graph(fn, per_graph), g1=ts.make_graph(fn1, per_graph),
                                     keep=(fn, fn1, bufs), eager=o))
                except Exception as e:
                    row["error"] = type(e).__name__ + ": " + str(e).replace("\n", " ")[:300]
                rows.append(row)
        time_rows(live, calls, args.repeats, per_graph)
        for r in rows:
            if "full_call" in r:
                log(f"  decode splits {r['cfg']['splits']} {r['variant'][:44]:44s} full {r['full_call']['median_us']:8.1f} us "
                    f"({r['full_call']['min_us']:.0f}-{r['full_call']['max_us']:.0f})  stage1 {r['stage1_only']['median_us']:8.1f}")
            else:
                log(f"  decode {r['variant']}: {r.get('error')}")
        res["decode"][str(depth)] = rows
        save()
        del live
        torch.cuda.empty_cache()
    log("done")


if __name__ == "__main__":
    main()
