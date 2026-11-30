# One 4096-token prefill chunk on a global layer over an L-token prefix, per-rank shapes (H 12, Hkv 4, D 128).
import os, sys, time, torch, itertools
sys.path.insert(0, os.path.dirname(__file__)); import relk
dev = "cuda"; H, HKV, D, E, NEW = 12, 4, 128, 1024, 4096
L = int(os.environ.get("L", 250000)); kvd = os.environ.get("KV", "bf16")
torch.manual_seed(0)
kdt = torch.bfloat16 if kvd == "bf16" else torch.float8_e5m2
kb = (torch.randn(L + NEW + 64, HKV, D, device=dev) * 0.5).to(torch.bfloat16).to(kdt); vb = torch.randn(L + NEW + 64, HKV, D, device=dev).to(torch.bfloat16).to(kdt)
loc = torch.arange(L + NEW, device=dev, dtype=getattr(torch, os.environ.get("IDX", "int32")))
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
q = torch.randn(NEW, H, D, dtype=torch.bfloat16, device=dev); bias = torch.randn(NEW, H, E, dtype=torch.bfloat16, device=dev)
def run(bn, rows, sp):
    return relk.rel_bias_attention(q, kb, vb, bias, loc[:L], t([0]), t([NEW]), t([0]), t([L + NEW]), [NEW], scale=D ** -0.5,
                                   kv_first=t([0]), new_loc=loc[L:], block_n=bn, row_tile=rows, num_splits=sp, window=int(os.environ.get("WIN", 0)), out_dtype=torch.float32)
grid = itertools.product([int(x) for x in os.environ.get("BN", "64").split(",")], [int(x) for x in os.environ.get("ROWS", "32").split(",")],
                         [None if x == "d" else int(x) for x in os.environ.get("SP", "d").split(",")])
for bn, rows, sp in grid:
    try:
        o, _ = run(bn, rows, sp); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(os.environ.get("N", 3))): run(bn, rows, sp)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) / int(os.environ.get("N", 3)) * 1e3
        tf = 2 * NEW * H * (L + NEW / 2) * D * 2 / (ms / 1e3) / 1e12
        print(f"prefill L={L} kv={kvd} warps={os.environ.get('KW','4')} stages={os.environ.get('KS','2')} block_n={bn} rows={rows} splits={sp}: {ms:.1f} ms ({tf:.1f} TFLOP/s) finite={bool(torch.isfinite(o).all())}", flush=True)
    except Exception as e:
        print(f"prefill block_n={bn} rows={rows} splits={sp}: FAILED {str(e)[:100]}", flush=True)
