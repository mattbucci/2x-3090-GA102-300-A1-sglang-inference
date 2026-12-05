"""[3090 qwen4-ampere] Split-K packed sparse decode vs the chunk-prefill packed decode it replaces on sm_8x:
same contract (packed K/V per request, relative indices with -1 past the valid count), bf16 tolerance; then a
microbenchmark at the served shape (TP=2: 8 query heads on 1 KV head, head dim 256, top-k 2048)."""
import torch
import triton

from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_packed_decode_splitk_triton,
    sparse_gqa_packed_decode_triton,
)


def case(batch, q_heads, kv_heads, topk, valid, dim=256, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, q_heads, dim, device="cuda", dtype=dtype, generator=g)
    k = torch.randn(batch * topk, kv_heads, dim, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(batch * topk, kv_heads, dim, device="cuda", dtype=dtype, generator=g)
    valid = torch.tensor(valid, device="cuda", dtype=torch.int32)
    rel = torch.arange(topk, device="cuda", dtype=torch.int32).expand(batch, -1)
    rel = rel.masked_fill(rel >= valid[:, None], -1).contiguous()
    cu_q = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    cu_k = torch.arange(0, (batch + 1) * topk, topk, device="cuda", dtype=torch.int32)
    return q, k, v, rel, cu_q, cu_k, valid, dim ** -0.5


worst = 0.0
for batch, qh, kvh, topk, valid in [
    (1, 8, 1, 2048, [2048]), (1, 8, 1, 2048, [146]), (1, 8, 1, 2048, [1]), (3, 8, 1, 2048, [2048, 700, 33]),
    (2, 16, 2, 2048, [2048, 1500]), (1, 8, 1, 512, [512]), (4, 8, 1, 2048, [2047, 2049 - 1, 64, 1000]),
]:
    args = case(batch, qh, kvh, topk, valid)
    ref = sparse_gqa_packed_decode_triton(*args)
    for st in (32, 64, 128):
        out = sparse_gqa_packed_decode_splitk_triton(*args, split_tokens=st)
        err = (out.float() - ref.float()).abs().max().item()
        worst = max(worst, err)
        assert err < 2e-2, (batch, qh, kvh, topk, valid, st, err)
print(f"ok: split-K matches the chunk-prefill decode, worst abs err {worst:.2e}")

args = case(1, 8, 1, 2048, [2048])
for name, fn in [("chunk-prefill", lambda: sparse_gqa_packed_decode_triton(*args))] + [
    (f"split-K {st}", (lambda st=st: sparse_gqa_packed_decode_splitk_triton(*args, split_tokens=st))) for st in (32, 64, 128)
]:
    ms = triton.testing.do_bench(fn, warmup=50, rep=300)
    print(f"{name:16s} {ms * 1000:7.1f} us")
