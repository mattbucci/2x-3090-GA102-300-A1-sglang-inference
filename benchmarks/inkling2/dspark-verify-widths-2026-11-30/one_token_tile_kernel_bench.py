# Width-1 verify (the no-draft tier): bs requests, one new token each, prefix P -- the grouped extend kernel at the shipped
# 32-row tile against a 16-row tile (the decode kernel's rows), global (window 0) and windowed (1024) layers, per-rank shapes.
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(__file__)); import relk
dev = "cuda"; H, HKV, D, E = 12, 4, 128, 1024
kdt = torch.float8_e5m2 if os.environ.get("KV", "e5m2") == "e5m2" else torch.bfloat16
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
def batch(bs, P, window):
    L = P + 1; slots = bs * L + 64
    kb = (torch.randn(slots, HKV, D, device=dev) * 0.5).to(torch.bfloat16).to(kdt); vb = torch.randn(slots, HKV, D, device=dev).to(torch.bfloat16).to(kdt)
    rails, newlocs, starts, firsts, off = [], [], [], [], 0
    for s in range(bs):
        loc = torch.arange(s * L, (s + 1) * L, device=dev, dtype=torch.int32)
        first = max(0, P - window) if window else 0
        rails.append(loc[first:P]); newlocs.append(loc[P:]); starts.append(off); firsts.append(first); off += P - first
    return kb, vb, dict(kv_indices=torch.cat(rails), q_start=t(list(range(bs))), q_len=t([1] * bs), kv_start=t(starts) - t(firsts),
                        kv_len=t([L] * bs), kv_first=t(firsts), new_loc=torch.cat(newlocs))
for window in (0, 1024):
    for P in (4000, 30000):
        for bs in (8, 24, 31):
            torch.manual_seed(0)
            kb, vb, a = batch(bs, P, window)
            q = torch.randn(bs, H, D, dtype=torch.bfloat16, device=dev); bias = torch.randn(bs, H, E, dtype=torch.bfloat16, device=dev)
            res = []
            for rows in (32, 16):
                for sp in (None, 4, 16):
                    run = lambda: relk.rel_bias_attention(q, kb, vb, bias, a["kv_indices"], a["q_start"], a["q_len"], a["kv_start"], a["kv_len"], [1] * bs,
                                                          scale=D ** -0.5, window=window, kv_first=a["kv_first"], new_loc=a["new_loc"], row_tile=rows,
                                                          num_splits=sp, out_dtype=torch.float32)
                    o, _ = run(); torch.cuda.synchronize()
                    for _ in range(10): run()
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    for _ in range(200): run()
                    torch.cuda.synchronize(); res.append(f"rows{rows}/sp{sp}={(time.perf_counter() - t0) / 200 * 1e6:.0f}us")
            print(f"window={window} P={P} bs={bs}: " + " ".join(res), flush=True)
            del kb, vb
