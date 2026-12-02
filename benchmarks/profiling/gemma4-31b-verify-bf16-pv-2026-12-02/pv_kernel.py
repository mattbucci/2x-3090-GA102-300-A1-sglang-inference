"""Copy of `_verify_mla_prefix_stage1` (serving tree /data/sglang-rebase-v0523,
python/sglang/kernels/ops/attention/verify_mla.py, read on 2026-12-02) with one extra constexpr, PV,
that selects the formulation of the softmax.V dot.  Everything else is the tree kernel, line for line.

  PV  P operand              V operand                 accumulate
   0  p.to(v.dtype)          load.to(CDT)              acc += dot            <- the tree's own line
   1  p.to(bfloat16)         load.to(bfloat16)         acc += dot            (b) as the brief words it
   2  p (fp32)               load.to(float32)          acc += dot, tf32      fp32 operands, Triton's NVIDIA default
   3  p (fp32)               load.to(float32)          acc += dot, ieee      true fp32 dot
   4  p.to(bfloat16)         load (float8_e5m2)        acc += dot            (c) mixed operands
   5  p.to(float8_e5m2)      load (float8_e5m2)        acc += dot            upstream's non-upcast line
   6  p.to(float16)          load.to(float16)          acc += dot            (d)
   7  p.to(bfloat16)         load.to(bfloat16)         acc = dot(.., acc)    (e) accumulator inside the dot
   8  p.to(float16)          load.to(float16)          acc = dot(.., acc)    (e)
   9  p.to(float16)          load.to(float16)          acc += dot(out=f16)   (e) fp16 inside a tile, fp32 across
  10  p.to(bfloat16)         load.to(bfloat16)         acc += dot(out=f16)   (e) same with bf16 operands
  11  -                      load.to(CDT)              none                  timing floor, wrong output
  12  (p * 2**12).to(f16)    load.to(float16)          acc += dot * 2**-12   (e) fp16 with the weights pre-scaled
                                                                             away from the subnormal range
  13  p.to(float16)          load.to(float16)          acc += dot            beyond the brief: the QK dot in fp16
                                                                             as well (q.to(fp16), K.to(fp16));
                                                                             e5m2 -> fp16 is a byte shift
  14  p.to(v.dtype)          one bf16 tile loaded      acc += dot            timing only, wrong output: the dot
                             before the loop                                 and the accumulate without any V
                                                                             load / conversion in the loop
"""

import triton
import triton.language as tl


@triton.jit
def _active_splits(seqlen, num_splits, BLOCK_N: tl.constexpr):
    return tl.maximum(1, tl.minimum(num_splits, seqlen // BLOCK_N))


@triton.jit
def _pv_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale,
    k_scale,
    v_scale,
    qo_indptr,
    kv_indptr,
    kv_indices,
    Att_Out,  # [BS, H_Q, MAX_N_SPLITS, L_EXT, Dv] bf16
    Att_Lse,  # [BS, H_Q, MAX_N_SPLITS, L_EXT]     fp32
    num_splits,  # launched split count
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_vbs,
    stride_buf_kh,
    stride_buf_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    H_Q: tl.constexpr,
    L_EXT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    PE_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DNOPE: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    UPCAST_K: tl.constexpr = False,
    SLIDING_WINDOW_SIZE: tl.constexpr = 0,
    PV: tl.constexpr = 0,
):
    cur_batch = tl.program_id(0)
    head_block = tl.program_id(1)
    CDT: tl.constexpr = tl.float16 if PV == 13 else (Q.dtype.element_ty if UPCAST_K else K_Buffer.dtype.element_ty)
    split_kv_id = tl.program_id(2)

    R: tl.constexpr = BLOCK_H * L_EXT

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    active = _active_splits(cur_batch_seq_len, num_splits, BLOCK_N)

    if split_kv_id < active:
        head_start = head_block * BLOCK_H
        offs_h = head_start + tl.arange(0, BLOCK_H)
        if HAS_KV_HEADS:
            kv_head_off_k = (head_start // KV_GROUP_NUM) * stride_buf_kh
            kv_head_off_v = (head_start // KV_GROUP_NUM) * stride_buf_vh
        else:
            kv_head_off_k = 0
            kv_head_off_v = 0
        offs_l = tl.arange(0, L_EXT)
        offs_dn = tl.arange(0, BLOCK_DNOPE)
        offs_dp = tl.arange(0, BLOCK_DPE)
        offs_dv = tl.arange(0, BLOCK_DV)

        cur_q_start = tl.load(qo_indptr + cur_batch)
        l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
        row_mask = tl.reshape((offs_h[:, None] < H_Q) & (offs_l[None, :] < l_ext), (R,))
        if SLIDING_WINDOW_SIZE > 0:
            row_q_id = tl.reshape(
                offs_h[:, None] * 0 + offs_l[None, :] + cur_batch_seq_len, (R,)
            )

        kv_len_per_split = cur_batch_seq_len // active
        split_start = kv_len_per_split * split_kv_id
        split_end = tl.where(
            split_kv_id == active - 1, cur_batch_seq_len, split_start + kv_len_per_split
        )

        q_row = tl.reshape(
            (cur_q_start + offs_l)[None, :] * stride_qbs + offs_h[:, None] * stride_qh,
            (R,),
        )
        q_nope = tl.load(
            Q + q_row[:, None] + offs_dn[None, :],
            mask=row_mask[:, None] & (offs_dn[None, :] < NOPE_DIM),
            other=0.0,
        ).to(CDT)
        if PE_DIM > 0:
            q_pe = tl.load(
                Q + q_row[:, None] + (NOPE_DIM + offs_dp)[None, :],
                mask=row_mask[:, None] & (offs_dp[None, :] < PE_DIM),
                other=0.0,
            ).to(CDT)

        e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, BLOCK_DV], dtype=tl.float32)
        if PV == 14:
            kv_loc0 = tl.load(kv_indices + cur_batch_kv_start_idx + split_start + tl.arange(0, BLOCK_N))
            v = tl.load(
                V_Buffer + kv_loc0[:, None] * stride_buf_vbs + kv_head_off_v + offs_dv[None, :],
                mask=offs_dv[None, :] < V_HEAD_DIM,
                other=0.0,
            ).to(CDT)

        for start_n in tl.range(split_start, split_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < split_end
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n, mask=n_mask, other=0
            )
            base = kv_loc[None, :] * stride_buf_kbs + kv_head_off_k
            k_nope = tl.load(
                K_Buffer + base + offs_dn[:, None],
                mask=(offs_dn[:, None] < NOPE_DIM) & n_mask[None, :],
                other=0.0,
            ).to(CDT)
            qk = tl.dot(q_nope, k_nope)
            if PE_DIM > 0:
                k_pe = tl.load(
                    K_Buffer + base + (NOPE_DIM + offs_dp)[:, None],
                    mask=(offs_dp[:, None] < PE_DIM) & n_mask[None, :],
                    other=0.0,
                ).to(CDT)
                qk += tl.dot(q_pe, k_pe)
            qk *= sm_scale * k_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            if SLIDING_WINDOW_SIZE > 0:
                qk = tl.where(
                    row_q_id[:, None] <= (offs_n[None, :] + SLIDING_WINDOW_SIZE),
                    qk,
                    float("-inf"),
                )

            if PV == 0 or PV == 11 or PV == 13:
                v = tl.load(
                    V_Buffer
                    + kv_loc[:, None] * stride_buf_vbs
                    + kv_head_off_v
                    + offs_dv[None, :],
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                ).to(CDT)
            elif PV != 14:
                v_raw = tl.load(
                    V_Buffer
                    + kv_loc[:, None] * stride_buf_vbs
                    + kv_head_off_v
                    + offs_dv[None, :],
                    mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                    other=0.0,
                )
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc *= re_scale[:, None]
            if PV == 0 or PV == 13 or PV == 14:
                acc += tl.dot(p.to(v.dtype), v)
            elif PV == 1:
                acc += tl.dot(p.to(tl.bfloat16), v_raw.to(tl.bfloat16))
            elif PV == 2:
                acc += tl.dot(p, v_raw.to(tl.float32), input_precision="tf32")
            elif PV == 3:
                acc += tl.dot(p, v_raw.to(tl.float32), input_precision="ieee")
            elif PV == 4:
                acc += tl.dot(p.to(tl.bfloat16), v_raw)
            elif PV == 5:
                acc += tl.dot(p.to(v_raw.dtype), v_raw)
            elif PV == 6:
                acc += tl.dot(p.to(tl.float16), v_raw.to(tl.float16))
            elif PV == 7:
                acc = tl.dot(p.to(tl.bfloat16), v_raw.to(tl.bfloat16), acc)
            elif PV == 8:
                acc = tl.dot(p.to(tl.float16), v_raw.to(tl.float16), acc)
            elif PV == 9:
                acc += tl.dot(p.to(tl.float16), v_raw.to(tl.float16), out_dtype=tl.float16).to(tl.float32)
            elif PV == 10:
                acc += tl.dot(p.to(tl.bfloat16), v_raw.to(tl.bfloat16), out_dtype=tl.float16).to(tl.float32)
            elif PV == 12:
                acc += tl.dot((p * 4096.0).to(tl.float16), v_raw.to(tl.float16)) * (1.0 / 4096.0)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        acc *= v_scale
        o_row = tl.reshape(
            cur_batch * stride_ob
            + offs_h[:, None] * stride_oh
            + split_kv_id * stride_os
            + offs_l[None, :] * stride_ol,
            (R,),
        )
        tl.store(
            Att_Out + o_row[:, None] + offs_dv[None, :],
            (acc / e_sum[:, None]).to(Att_Out.dtype.element_ty),
            mask=row_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        )
        lse_row = tl.reshape(
            cur_batch * stride_lb
            + offs_h[:, None] * stride_lh
            + split_kv_id * stride_ls
            + offs_l[None, :],
            (R,),
        )
        tl.store(Att_Lse + lse_row, e_max + tl.log(e_sum), mask=row_mask)


PV_NAMES = {
    0: "copy of the tree kernel (control)",
    1: "(b) P.to(bf16) x V.to(bf16), fp32 acc",
    2: "fp32 P x fp32 V, tf32 dot",
    3: "fp32 P x fp32 V, ieee dot",
    4: "(c) P.to(bf16) x V left in float8_e5m2 (mixed dot)",
    5: "P.to(e5m2) x V e5m2 (upstream's non-upcast line)",
    6: "(d) P.to(fp16) x V.to(fp16), fp32 acc",
    7: "(e) bf16 operands, acc passed into tl.dot",
    8: "(e) fp16 operands, acc passed into tl.dot",
    9: "(e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles",
    10: "(e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles",
    11: "no P.V at all (timing floor, wrong output)",
    12: "(e) fp16 operands with P pre-scaled by 2^12, fp32 acc",
    13: "beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc",
    14: "bf16 dot on one V tile loaded before the loop (no V load / conversion; timing only, wrong output)",
}
VALID_OUTPUT = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13)
