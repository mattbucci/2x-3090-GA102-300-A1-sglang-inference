
# Microbench of the rel-bias decode and 8-token verify kernels at depth, per rank shapes of Inkling-2-Mini (H 12, Hkv 4, D 128).
import os, sys, time, torch, itertools
sys.path.insert(0, os.path.dirname(__file__)); import relk
dev = "cuda"; H, HKV, D, E = 12, 4, 128, 1024
L = int(os.environ.get("L", 250000)); kvd = os.environ.get("KV", "bf16"); mode = sys.argv[1]
torch.manual_seed(0)
NEW = 1 if mode == "decode" else 8
slots = L + NEW + 64
kdt = torch.bfloat16 if kvd == "bf16" else torch.float8_e5m2
kb = (torch.randn(slots, HKV, D, device=dev) * 0.5).to(torch.bfloat16).to(kdt); vb = (torch.randn(slots, HKV, D, device=dev)).to(torch.bfloat16).to(kdt)
loc = torch.arange(slots - 64, device=dev, dtype=torch.int32)  # contiguous, as after one cold prefill
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
q = torch.randn(NEW, H, D, dtype=torch.bfloat16, device=dev); bias = torch.randn(NEW, H, E, dtype=torch.bfloat16, device=dev)
def run(block_n, splits):
    if mode == "decode":
        return relk.rel_bias_attention(q, kb, vb, bias, loc, t([0]), t([1]), t([0]), t([L + 1]), [1], scale=D ** -0.5,
                                       decode=True, block_n=block_n, num_splits=splits, out_dtype=torch.float32)
    return relk.rel_bias_attention(q, kb, vb, bias, loc[:L], t([0]), t([NEW]), t([0]), t([L + NEW]), [NEW], scale=D ** -0.5,
                                   kv_first=t([0]), new_loc=loc[L:L + NEW], block_n=block_n, num_splits=splits, out_dtype=torch.float32)
ref = None
for block_n, splits in itertools.product([int(x) for x in os.environ.get("BN", "64").split(",")], [None if x == "d" else int(x) for x in os.environ.get("SP", "d").split(",")]):
    try:
        o, _ = run(block_n, splits); torch.cuda.synchronize()
        for _ in range(5): run(block_n, splits)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(40): run(block_n, splits)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) / 40 * 1e3
        gbs = (L * HKV * D * 2 * (2 if kvd == "bf16" else 1)) / ms / 1e6
        print(f"{mode} L={L} kv={kvd} warps={os.environ.get('KW','-')} stages={os.environ.get('KS','-')} block_n={block_n} splits={splits}: {ms:.3f} ms ({gbs:.0f} GB/s) finite={bool(torch.isfinite(o).all())}", flush=True)
    except Exception as e:
        print(f"{mode} block_n={block_n} splits={splits}: FAILED {str(e)[:120]}", flush=True)
