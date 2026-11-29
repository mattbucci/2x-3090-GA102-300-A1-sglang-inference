# Triton rms_norm / qk_l2_clip / attn_res vs the torch reference at Inkling-2-Mini shapes (hidden 2304, head 128).
import torch
from sglang.kernels.ops import inkling2_ampere as M
torch.manual_seed(0)
dev = "cuda"
worst = {}


def rec(name, got, ref):
    got, ref = got.float(), ref.float()
    err = ((got - ref).abs().max() / ref.abs().max().clamp(min=1e-6)).item()
    exact = torch.equal(got, ref)
    worst[name] = max(worst.get(name, 0.0), err)
    print(f"{name:52s} rel err {err:.2e} {'bit-exact' if exact else ''}")


for T in (1, 7, 300):
    for dt in (torch.bfloat16, torch.float32):
        x = torch.randn(T, 2304, device=dev, dtype=dt) * 3
        w = torch.randn(2304, device=dev); pw = torch.randn(2304, device=dev)
        for weight, pre in ((w, None), (w, pw), (None, None)):
            for od in (None, torch.float32):
                rec(f"rms_norm T={T} {str(dt)[6:]} w={weight is not None} pre={pre is not None} out={od}",
                    M.rms_norm(x, weight, 1e-6, pre_weight=pre, output_dtype=od),
                    M._rms_norm_torch(x, weight, 1e-6, pre_weight=pre, output_dtype=od))
        out = torch.empty(T, 2304, device=dev, dtype=torch.bfloat16)
        M.rms_norm(x, w, 1e-6, out=out, output_dtype=torch.bfloat16)
        rec(f"rms_norm out= T={T}", out, M._rms_norm_torch(x, w, 1e-6, output_dtype=torch.bfloat16))
    # 3D head-dim norm: [T, heads, 128]
    xh = torch.randn(T, 12, 128, device=dev, dtype=torch.bfloat16)
    wh = torch.randn(128, device=dev)
    rec(f"rms_norm 3D head T={T}", M.rms_norm(xh, wh, 1e-6), M._rms_norm_torch(xh, wh, 1e-6))
    for heads in (12, 4):
        x = torch.randn(T, heads, 128, device=dev, dtype=torch.bfloat16) * 4
        for scale in (None, torch.rand(128, device=dev) + 0.5, torch.rand(heads, 128, device=dev) + 0.5):
            for osc in (None, torch.rand(T, device=dev) + 0.5, torch.rand(T * heads, device=dev) + 0.5):
                for thr in (1.0, 50.0):
                    tag = f"qk_l2_clip T={T} h={heads} scale={None if scale is None else tuple(scale.shape)} os={None if osc is None else osc.numel()} thr={thr}"
                    rec(tag, M.qk_l2_clip_fwd(x, thr, 1e-6, scale=scale, output_scale=osc),
                        M._qk_l2_clip_torch(x, thr, 1e-6, scale=scale, output_scale=osc))
    for n in (2, 5, 8):
        blocks = [torch.randn(T, 2304, device=dev, dtype=torch.bfloat16) * (i + 1) for i in range(n)]
        add = torch.randn(T, 2304, device=dev, dtype=torch.bfloat16)
        for Q in (1, 3, 4):
            q = torch.randn(Q, 2304, device=dev) * 2304 ** -0.5
            for a in (None, add):
                for nv in (False, True):
                    got = M.attn_res(blocks, a, q, normalize_values=nv)
                    ref = M._attn_res_torch(blocks, a, q, normalize_values=nv)
                    assert len(got) == Q and all(g.is_contiguous() for g in got)
                    rec(f"attn_res T={T} n={n} Q={Q} add={a is not None} nv={nv}", torch.stack(got), torch.stack(ref))
print("WORST", max(worst.values()))
print("PASS" if max(worst.values()) < 1e-2 else "FAIL")
