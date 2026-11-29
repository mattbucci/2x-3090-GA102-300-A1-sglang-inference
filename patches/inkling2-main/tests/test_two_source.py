# Two-source extend (prefix rail + new write locs) and fixed-grid mode vs the fp32 reference.
# bf16 on CUDA; under TRITON_INTERPRET=1 (CPU) the interpreter is only valid in fp32, so the test switches dtype.
import os, torch
dev = "cuda" if os.environ.get("TRITON_INTERPRET") != "1" else "cpu"
dt = torch.bfloat16 if dev == "cuda" else torch.float32
from sglang.kernels.ops.attention.inkling2_rel_bias_ampere import rel_bias_attention
torch.manual_seed(0)
H, HKV, D, E = 12, 4, 64, 256
def ref(q, k, v, bias, pos, window, scale):
    L = k.shape[0]; G = H // HKV
    kk = k.float().repeat_interleave(G, 1); vv = v.float().repeat_interleave(G, 1)
    s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * scale
    dist = pos[:, None] - torch.arange(L, device=pos.device)[None, :]
    vis = dist >= 0
    if window: vis &= dist < window
    b = bias.float().permute(1, 0, 2).gather(-1, dist.clamp(0, E - 1)[None].expand(H, -1, -1))
    b = torch.where((dist >= 0) & (dist < E), b, torch.zeros_like(b))
    s = torch.where(vis[None], s + b, torch.full_like(s, float("-inf")))
    return torch.einsum("hnl,lhd->nhd", torch.softmax(s, -1), vv), torch.logsumexp(s, -1).T
worst = 0.0
for window, prefix, new, fixed, pad in ((0, 150, 40, False, 0), (128, 150, 40, False, 0), (0, 150, 40, True, 24), (128, 300, 7, True, 9), (0, 0, 33, True, 0)):
    slots = prefix + new + 32
    kb = torch.randn(slots, HKV, D, dtype=dt, device=dev); vb = torch.randn_like(kb)
    perm = torch.randperm(slots).to(torch.int32).to(dev)
    L = prefix + new
    T = new + pad
    q = torch.randn(T, H, D, dtype=dt, device=dev); bias = torch.randn(T, H, E, dtype=dt, device=dev)
    # prefix rail: window-clipped tail of the prefix when window > 0
    first = max(0, prefix - window) if window else 0
    rail = perm[first:prefix]; newloc = perm[prefix:L]
    t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    kv_first = t([first]); kv_len = t([L])
    newloc_padded = torch.cat([newloc, torch.zeros(pad, dtype=torch.int32, device=dev)])
    o, lse = rel_bias_attention(q, kb, vb, bias, rail, t([0]), t([new]), t([0]) - kv_first, kv_len, [new],
                                scale=D ** -0.5, window=window, kv_first=kv_first, new_loc=newloc_padded, fixed_blocks=fixed)
    kk = kb[perm[:L].long()]; vv = vb[perm[:L].long()]
    ro, rl = ref(q[:new], kk, vv, bias[:new], torch.arange(prefix, L, device=dev), window, D ** -0.5)
    e = ((o[:new].float() - ro).abs().max() / ro.abs().max()).item(); worst = max(worst, e)
    padded_ok = bool(torch.isfinite(o[new:].float()).all()) if pad else True
    print(f"window={window:3} prefix={prefix:3} new={new:2} fixed={fixed} pad={pad:2}: err {e:.2e}  lse err {(lse[:new]-rl).abs().max().item():.1e}  padded rows finite={padded_ok}")
    worst = max(worst, 0 if padded_ok else 1)
print("WORST", worst, "PASS" if worst < 2e-2 else "FAIL")
