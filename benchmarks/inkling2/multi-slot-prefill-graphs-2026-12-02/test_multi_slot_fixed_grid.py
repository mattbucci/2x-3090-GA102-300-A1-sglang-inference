# Multi-slot prefill-graph block tables (issue #37): several requests with DIFFERENT extend lengths in one token bucket,
# block tables built on device from q_len (rel_bias_attention(fixed_blocks=True) with more than one sequence).
#   (a) vs the fp32 reference, global and windowed layers, bf16 and fp8 e5m2 KV, zero-length slots included
#   (b) vs the host-list tables with the same tile and split count: bit-identical
#   (c) captured once as [T, 0, ..., 0] (how the prefill graph runner captures a bucket), replayed after the lengths,
#       rails and contents are rewritten in place: replay == the same call run eagerly, for every split tried
#   (d) one request alone in an 8-slot grid costs what it costs in the single-slot grid (kernel time, 130K keys)
# Shapes are the serving call's: 12 query / 4 KV heads a rank (TP=2), head dim 128, rel extent 1024, int32 slot tables.
import time

import torch

from sglang.kernels.ops.attention.inkling2_rel_bias_ampere import rel_bias_attention

dev, dt = "cuda", torch.bfloat16
torch.manual_seed(0)
H, HKV, D, E = 12, 4, 128, 1024
SCALE = D ** -0.5


def ref(q, k, v, bias, pos, window):
    L = k.shape[0]
    G = H // HKV
    kk = k.float().repeat_interleave(G, 1)
    vv = v.float().repeat_interleave(G, 1)
    s = torch.einsum("nhd,lhd->hnl", q.float(), kk) * SCALE
    dist = pos[:, None] - torch.arange(L, device=dev)[None, :]
    vis = dist >= 0
    if window:
        vis = vis & (dist < window)
    b = bias.float().permute(1, 0, 2).gather(-1, dist.clamp(0, E - 1)[None].expand(H, -1, -1))
    s = s + torch.where((dist >= 0) & (dist < E), b, torch.zeros_like(b))
    s = torch.where(vis[None], s, torch.full_like(s, float("-inf")))
    return torch.einsum("hnl,lhd->nhd", torch.softmax(s, -1), vv), torch.logsumexp(s, -1).T


class Pool:
    """A paged pool and the fixed-size buffers a prefill graph reads: rails, lengths, write ids."""

    def __init__(self, slots, n_seqs, T, window, kv_dtype, rail_cap):
        self.n, self.T, self.window = n_seqs, T, window
        self.kb = torch.randn(slots, HKV, D, dtype=dt, device=dev).to(kv_dtype)
        self.vb = torch.randn(slots, HKV, D, dtype=dt, device=dev).to(kv_dtype)
        self.slots = slots
        i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)
        self.kv_indices, self.new_loc = i32(rail_cap), i32(T)
        self.q_start, self.q_len, self.kv_start, self.kv_len, self.kv_first = i32(n_seqs), i32(n_seqs), i32(n_seqs), i32(n_seqs), i32(n_seqs)
        self.q = torch.randn(T, H, D, dtype=dt, device=dev)
        self.bias = torch.randn(T, H, E, dtype=dt, device=dev)

    def fill(self, prefixes, news):
        """Rewrite every buffer in place for requests with these prefix and extend lengths."""
        assert len(prefixes) == len(news) == self.n and sum(news) <= self.T
        perm = torch.randperm(self.slots, device=dev).to(torch.int32)
        self.q.copy_(torch.randn_like(self.q))
        self.bias.copy_(torch.randn_like(self.bias))
        self.seqs, self.news, self.prefixes = [], list(news), list(prefixes)
        off = rail_off = q_off = 0
        self.kv_indices.zero_()
        self.new_loc.zero_()
        for s, (p, n) in enumerate(zip(prefixes, news)):
            loc = perm[off:off + p + n]
            off += p + n
            first = max(0, p - self.window) if self.window else 0
            self.kv_indices[rail_off:rail_off + p - first] = loc[first:p]
            self.new_loc[q_off:q_off + n] = loc[p:]
            self.q_start[s], self.q_len[s], self.kv_len[s], self.kv_first[s] = q_off, n, p + n, first
            self.kv_start[s] = rail_off - first
            self.seqs.append(loc)
            rail_off += p - first
            q_off += n

    def call(self, **kw):
        return rel_bias_attention(self.q, self.kb, self.vb, self.bias, self.kv_indices, self.q_start, self.q_len,
                                  self.kv_start, self.kv_len, kw.pop("q_len_cpu", None) or self.news, scale=SCALE,
                                  window=self.window, kv_first=self.kv_first, new_loc=self.new_loc,
                                  out_dtype=torch.float32, **kw)

    def reference(self):
        out = torch.zeros(self.T, H, D, device=dev)
        q_off = 0
        for s, (p, n) in enumerate(zip(self.prefixes, self.news)):
            if n:
                rows = slice(q_off, q_off + n)
                loc = self.seqs[s].long()
                out[rows], _ = ref(self.q[rows], self.kb[loc].to(dt), self.vb[loc].to(dt), self.bias[rows],
                                   torch.arange(p, p + n, device=dev), self.window)
            q_off += n
        return out, q_off


worst = 0.0
bit_ok = True
SPLITS = [  # (prefixes, extend lengths), 8 slots
    ([300, 0, 0, 0, 0, 0, 0, 0], [64, 0, 0, 0, 0, 0, 0, 0]),
    ([300, 40, 1500, 0, 7, 0, 0, 0], [20, 1, 30, 0, 13, 0, 0, 0]),
    ([10, 20, 30, 40, 50, 60, 70, 80], [8, 8, 8, 8, 8, 8, 8, 8]),
    ([0, 2000, 0, 900, 0, 0, 0, 0], [31, 2, 11, 9, 0, 0, 0, 11]),
    ([1200, 0, 0, 0, 0, 0, 0, 3], [0, 0, 0, 0, 0, 0, 0, 5]),
    ([5, 5, 5, 5, 5, 5, 5, 5], [1, 1, 1, 1, 1, 1, 1, 1]),
]
for kv_dtype in (torch.bfloat16, torch.float8_e5m2):
    for window in (0, 1024):
        pool = Pool(8192, 8, 64, window, kv_dtype, rail_cap=8 * 4096)
        for prefixes, news in SPLITS:
            pool.fill(prefixes, news)
            o, lse = pool.call(fixed_blocks=True, block_memo={})
            r, used = pool.reference()
            e = ((o[:used] - r[:used]).abs().max() / r[:used].abs().max()).item()
            worst = max(worst, e)
            assert o[used:].abs().max().item() == 0.0 if used < pool.T else True, "rows past the extend are not zero"
            # (b) the host-list tables with the same kernel configuration
            o2, lse2 = pool.call(fixed_blocks=True, block_memo={}, num_splits=16, block_n=64)
            o3, lse3 = pool.call(num_splits=16, block_n=64, row_tile=32)
            same = torch.equal(o2[:used], o3[:used]) and torch.equal(lse2[:used], lse3[:used])
            bit_ok &= same
        print(f"kv={str(kv_dtype).split('.')[-1]:12} window={window:4}: worst rel err vs fp32 ref so far {worst:.2e}; "
              f"device tables == host tables bit-identical: {bit_ok}")

# (c) capture as the prefill graph runner does (one request fills the bucket, the other slots are empty), replay other splits
cap_ok = True
for kv_dtype in (torch.bfloat16, torch.float8_e5m2):
    for window, T in ((0, 64), (1024, 64), (0, 8), (0, 256)):
        pool = Pool(16384, 8, T, window, kv_dtype, rail_cap=8 * 4096)
        pool.fill([300] + [0] * 7, [T] + [0] * 7)
        cap_lens = [T] + [0] * 7
        memo = {}
        pool.call(fixed_blocks=True, block_memo=memo, q_len_cpu=cap_lens)
        torch.cuda.synchronize()  # warm the JIT outside capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            go, glse = pool.call(fixed_blocks=True, block_memo={}, q_len_cpu=cap_lens)
        for prefixes, news in SPLITS + [([4000, 0, 0, 0, 0, 0, 0, 0], [T, 0, 0, 0, 0, 0, 0, 0])]:
            if sum(news) > T:
                continue
            pool.fill(prefixes, news)
            g.replay()
            eo, elo = pool.call(fixed_blocks=True, block_memo={}, q_len_cpu=cap_lens)  # the graph's own configuration, eager
            torch.cuda.synchronize()
            r, used = pool.reference()
            same = torch.equal(go, eo) and torch.equal(glse[:used], elo[:used])
            e = ((go[:used] - r[:used]).abs().max() / r[:used].abs().max()).item()
            worst = max(worst, e)
            cap_ok &= same
        print(f"capture kv={str(kv_dtype).split('.')[-1]:12} window={window:4} bucket={T:3}: replay == eager {cap_ok}, worst rel err vs fp32 ref {worst:.2e}")

# (d) one request alone: the 8-slot grid against the single-slot grid, fp8 e5m2 KV, a 130K prefix on a global layer
print("one request alone, 130K-key prefix, global layer, fp8 e5m2 KV (ms a layer visit, median of 200):")
for T in (1, 8, 64, 256):
    row = []
    for n_seqs in (1, 8):
        pool = Pool(140000, n_seqs, T, 0, torch.float8_e5m2, rail_cap=n_seqs * 131072)
        pool.fill([130000] + [0] * (n_seqs - 1), [T] + [0] * (n_seqs - 1))
        memo = {}
        for _ in range(5):
            pool.call(fixed_blocks=True, block_memo=memo)
        torch.cuda.synchronize()
        ts = []
        for _ in range(200):
            t0 = time.perf_counter()
            pool.call(fixed_blocks=True, block_memo=memo)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        row.append(sorted(ts)[100] * 1e3)
    print(f"  bucket {T:3}: single-slot grid {row[0]:.3f} ms, 8-slot grid {row[1]:.3f} ms")

ok = worst < 2e-2 and bit_ok and cap_ok
print("WORST", worst, "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
