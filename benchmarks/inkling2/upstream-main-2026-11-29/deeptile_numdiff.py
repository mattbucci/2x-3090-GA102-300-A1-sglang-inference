# Same inputs through the old tile (64 keys x 48 splits) and the deep tile (128 x 96): how far apart are the outputs,
# and how far is fp8 e5m2 KV from bf16 KV? One needle key gets a boosted logit so the softmax has a real peak.
import os, sys, torch
sys.path.insert(0, os.environ["RELDIR"]); import inkling2_rel_bias_ampere as relk
dev = "cuda"; H, HKV, D, E, L = 12, 4, 128, 1024, 211000
torch.manual_seed(0)
t = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
k = torch.randn(L + 72, HKV, D, device=dev) * 0.35; v = torch.randn(L + 72, HKV, D, device=dev)
q = torch.randn(1, H, D, device=dev)
k[21000] = q[0].view(HKV, 3, D).mean(1) * 0.9            # a "needle" key aligned with the query, at depth 0.1
loc = torch.arange(L + 8, device=dev, dtype=torch.int32)
qb = q.to(torch.bfloat16); bias = torch.zeros(1, H, E, dtype=torch.bfloat16, device=dev)
def run(kdt, bn, sp):
    kb = k.to(torch.bfloat16).to(kdt); vb = v.to(torch.bfloat16).to(kdt)
    o, lse = relk.rel_bias_attention(qb, kb, vb, bias, loc, t([0]), t([1]), t([0]), t([L + 1]), [1], scale=D ** -0.5,
                                     decode=True, block_n=bn, num_splits=sp, out_dtype=torch.float32)
    return o.float(), lse.float()
rel = lambda a, b: ((a - b).abs().max() / b.abs().max()).item()
ob_old, lb_old = run(torch.bfloat16, 64, 48); ob_new, lb_new = run(torch.bfloat16, 128, 96)
of_old, lf_old = run(torch.float8_e5m2, 64, 48); of_new, lf_new = run(torch.float8_e5m2, 128, 96)
print(f"bf16 KV: old tile vs deep tile   output rel diff {rel(ob_new, ob_old):.2e}   lse abs diff {(lb_new - lb_old).abs().max().item():.2e}")
print(f"fp8  KV: old tile vs deep tile   output rel diff {rel(of_new, of_old):.2e}   lse abs diff {(lf_new - lf_old).abs().max().item():.2e}")
print(f"fp8 vs bf16 KV (old tile)        output rel diff {rel(of_old, ob_old):.2e}   lse abs diff {(lf_old - lb_old).abs().max().item():.2e}")
# needle weight: softmax mass on the aligned key, computed in fp64 from the same stored KV
for name, kdt in (("bf16", torch.bfloat16), ("fp8 ", torch.float8_e5m2)):
    kk = k.to(torch.bfloat16).to(kdt)[:L + 1]
    ps = []
    for h in range(H):
        s = (kk[:, h // 3].float() @ qb[0, h].float()).double() * D ** -0.5
        ps.append(torch.softmax(s, -1)[21000].item()); del s
    print(f"{name} KV: needle softmax weight per head  min {min(ps):.4f}  mean {sum(ps)/len(ps):.4f}  max {max(ps):.4f}")
