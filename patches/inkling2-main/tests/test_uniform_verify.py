# Multi-request spec verify (uniform 8-token blocks, device-built block tables) vs the fp32 reference, causal with
# rel bias and bidir (the draft), plus capture at bs 2 under a CUDA graph (the host-list path failed capture).
import torch
from sglang.kernels.ops.attention.inkling2_rel_bias_ampere import rel_bias_attention
dev, dt = "cuda", torch.bfloat16
torch.manual_seed(0)
H, HKV, D, E, NEW = 12, 4, 64, 256, 8
def ref(q, k, v, bias, pos, window, scale, lo=0):
    L = k.shape[0]; G = H // HKV
    kk = k.float().repeat_interleave(G, 1); vv = v.float().repeat_interleave(G, 1)
    s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * scale
    dist = pos[:, None] - torch.arange(L, device=dev)[None, :]
    if bias is None:  # bidir: the cached prefix from the anchored start + the whole block
        vis = (torch.arange(L, device=dev) >= lo)[None, :].expand(len(pos), -1)
    else:
        vis = dist >= 0
        if window: vis = vis & (dist < window)
        b = bias.float().permute(1, 0, 2).gather(-1, dist.clamp(0, E - 1)[None].expand(H, -1, -1))
        s = s + torch.where((dist >= 0) & (dist < E), b, torch.zeros_like(b))
    s = torch.where(vis[None], s, torch.full_like(s, float("-inf")))
    return torch.einsum("hnl,lhd->nhd", torch.softmax(s, -1), vv), torch.logsumexp(s, -1).T
def batch(prefixes, window):
    """Paged pool + rails for len(prefixes) requests that each verify NEW tokens."""
    Ls = [p + NEW for p in prefixes]; slots = sum(Ls) + 64
    kb = torch.randn(slots, HKV, D, dtype=dt, device=dev); vb = torch.randn_like(kb)
    perm = torch.randperm(slots, device=dev).to(torch.int32)
    rails, newlocs, starts, firsts, seqs, off, rail_off = [], [], [], [], [], 0, 0
    for p, L in zip(prefixes, Ls):
        loc = perm[off:off + L]; off += L
        first = max(0, p - window) if window else 0
        rails.append(loc[first:p]); newlocs.append(loc[p:]); starts.append(rail_off); firsts.append(first); seqs.append(loc)
        rail_off += p - first
    t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    bs = len(prefixes)
    args = dict(kv_indices=torch.cat(rails), q_start=t([NEW * s for s in range(bs)]), q_len=t([NEW] * bs),
                kv_start=t(starts) - t(firsts), kv_len=t(Ls), kv_first=t(firsts), new_loc=torch.cat(newlocs))
    return kb, vb, args, seqs, firsts
worst = 0.0
for bidir in (False, True):
    for window, prefixes in ((0, [150, 300]), (128, [150, 300, 40]), (40, [20, 300])):
        kb, vb, a, seqs, firsts = batch(prefixes, window)
        bs = len(prefixes); T = NEW * bs
        q = torch.randn(T, H, D, dtype=dt, device=dev)
        bias = None if bidir else torch.randn(T, H, E, dtype=dt, device=dev)
        o, lse = rel_bias_attention(q, kb, vb, bias, a["kv_indices"], a["q_start"], a["q_len"], a["kv_start"], a["kv_len"],
                                    [NEW] * bs, scale=D ** -0.5, window=window, kv_first=a["kv_first"], new_loc=a["new_loc"],
                                    bidir=bidir, out_dtype=torch.float32)
        for s, p in enumerate(prefixes):
            rows = slice(NEW * s, NEW * (s + 1))
            lo = (max(firsts[s], p - window - 1) if window else 0) if bidir else 0
            ro, rl = ref(q[rows], kb[seqs[s].long()], vb[seqs[s].long()], None if bidir else bias[rows],
                         torch.arange(p, p + NEW, device=dev), window, D ** -0.5, lo)
            e = ((o[rows].float() - ro).abs().max() / ro.abs().max()).item(); worst = max(worst, e)
        print(f"bidir={bidir!s:5} window={window:3} prefixes={prefixes}: worst err so far {worst:.2e}")
# capture at bs 2 (the overlap regime's verify graph), replay with new contents == eager
kb, vb, a, seqs, firsts = batch([150, 300], 0)
q = torch.randn(2 * NEW, H, D, dtype=dt, device=dev); bias = torch.randn(2 * NEW, H, E, dtype=dt, device=dev)
call = lambda: rel_bias_attention(q, kb, vb, bias, a["kv_indices"], a["q_start"], a["q_len"], a["kv_start"], a["kv_len"],
                                  [NEW, NEW], scale=D ** -0.5, kv_first=a["kv_first"], new_loc=a["new_loc"],
                                  out_dtype=torch.float32)
call(); torch.cuda.synchronize()  # warm the JIT outside capture
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    go, glse = call()
q.copy_(torch.randn_like(q)); bias.copy_(torch.randn_like(bias))
g.replay(); eo, else_ = call(); torch.cuda.synchronize()
cap = (go - eo).abs().max().item()
print(f"bs-2 capture: replay vs eager max diff {cap:.1e}")
worst = max(worst, cap)
print("WORST", worst, "PASS" if worst < 2e-2 else "FAIL")
