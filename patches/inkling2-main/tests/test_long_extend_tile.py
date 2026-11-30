# long-extend tile vs the 32-row x 64-key tile on the same inputs, and vs an fp32 reference at a small size
import os, sys, torch
sys.path.insert(0, "/home/letsrtfm/sglang-main-1129/python/sglang/kernels/ops/attention"); import inkling2_rel_bias_ampere as relk
dev = "cuda"; H, HKV, D, E = 12, 4, 128, 1024
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
worst = 0.0
for kvd, kdt in (("bf16", torch.bfloat16), ("e5m2", torch.float8_e5m2)):
    for L, NEW in ((0, 1024), (700, 1500), (5000, 4096)):
        torch.manual_seed(1)
        k = (torch.randn(L + NEW, HKV, D, device=dev) * 0.5).to(torch.bfloat16).to(kdt); v = torch.randn(L + NEW, HKV, D, device=dev).to(torch.bfloat16).to(kdt)
        loc = torch.arange(L + NEW, device=dev, dtype=torch.int64)
        q = torch.randn(NEW, H, D, dtype=torch.bfloat16, device=dev); bias = torch.randn(NEW, H, E, dtype=torch.bfloat16, device=dev)
        run = lambda: relk.rel_bias_attention(q, k, v, bias, loc[:L], t([0]), t([NEW]), t([0]), t([L + NEW]), [NEW], scale=D ** -0.5, kv_first=t([0]), new_loc=loc[L:], fixed_blocks=True, out_dtype=torch.float32)
        os.environ["SGLANG_INKLING2_AMPERE_LONG_EXTEND_TILE"] = "1"; o1, l1 = run()
        os.environ["SGLANG_INKLING2_AMPERE_LONG_EXTEND_TILE"] = "0"; o0, l0 = run()
        # fp32 reference
        kk = k.float().repeat_interleave(3, 1); vv = v.float().repeat_interleave(3, 1)
        pos = torch.arange(L, L + NEW, device=dev); dist = pos[:, None] - torch.arange(L + NEW, device=dev)[None, :]
        s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * D ** -0.5
        b = bias.float().permute(1, 0, 2).gather(-1, dist.clamp(0, E - 1)[None].expand(H, -1, -1))
        s = s + torch.where((dist >= 0) & (dist < E), b, torch.zeros_like(b))
        s = torch.where((dist >= 0)[None], s, torch.full_like(s, float("-inf")))
        ro = torch.einsum("hnl,lhd->nhd", torch.softmax(s, -1), vv); rl = torch.logsumexp(s, -1).T
        e1 = ((o1 - ro).abs().max() / ro.abs().max()).item(); e0 = ((o0 - ro).abs().max() / ro.abs().max()).item()
        worst = max(worst, e1)
        print(f"kv={kvd} prefix={L} new={NEW}: long tile err {e1:.2e} (old tile {e0:.2e}), lse abs err {(l1 - rl).abs().max().item():.1e}, long vs old {((o1 - o0).abs().max() / o0.abs().max()).item():.2e}")
print("WORST", worst, "PASS" if worst < 5e-3 else "FAIL")
