#!/usr/bin/env python
"""Part 2, cross-check: rebuild K and V of a full-attention layer from the checkpoint weights alone.

  k_raw = x @ dequant(AWQ k_proj)      (the loader copies k_proj into the V shard: v_raw == k_raw)
  n     = k_raw * rsqrt(mean(k_raw^2) + eps)          per KV head, fp32 (gemma_qkv_rmsnorm)
  V     = bf16(n)            K = bf16(n * w)           (unrotated dims; RoPE is the identity there)
  pool  = float8_e5m2 cast of both (MHATokenToKVPool.set_kv_buffer)

x is (a) 4,096 random Gaussian hidden states through the layer's real input_layernorm weight, and
(b) when a capture directory is given, the first 512 real rows the server fed to qkv_proj
(capture_hook/, hid-*.pt) -- for those the rebuilt V is also compared with the V the server computed.

usage: reconstruct_from_checkpoint.py <out.json> [<capture-dir>]     (GPU 0, small)
"""

import glob
import json
import os
import re
import sys

import torch
from safetensors import safe_open

M = "/home/letsrtfm/AI/models/hf-mattbucci/gemma-4-31B-AWQ"
OUT = sys.argv[1]
CAP = sys.argv[2] if len(sys.argv) > 2 else None
DEV = "cuda:0"
E5M2 = torch.float8_e5m2
EPS = 1e-6
idx = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_h = {}
d = torch.arange(512, device=DEV)
UNROT = ~((d < 64) | ((d >= 256) & (d < 320)))


def tensor(name):
    fn = idx[name]
    if fn not in _h:
        _h[fn] = safe_open(os.path.join(M, fn), "pt")
    return _h[fn].get_tensor(name)


def awq_dequant(prefix, group=128):
    """AutoAWQ GEMM layout: qweight [in, out/8] int32, nibble i of a word = column 8*col + ORDER[i]."""
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    qw, qz, sc = tensor(prefix + ".qweight").to(DEV), tensor(prefix + ".qzeros").to(DEV), tensor(prefix + ".scales").to(DEV)

    def unpack(p):
        out = torch.empty((p.shape[0], p.shape[1] * 8), dtype=torch.int32, device=DEV)
        for i in range(8):
            out[:, order[i]::8] = (p >> (4 * i)) & 0xF
        return out

    iw, iz = unpack(qw), unpack(qz)
    w = (iw - iz.repeat_interleave(group, dim=0)).float() * sc.float().repeat_interleave(group, dim=0)
    return w  # [in, out]


def build(x, w_proj, c):
    """x [n, 5376] -> V, K as the server stores them, 4 KV heads x 512."""
    kr = (x.float() @ w_proj).to(torch.bfloat16).reshape(x.shape[0], -1, 512)  # the linear's bf16 output
    xf = kr.float()
    n = xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) / 512 + EPS)
    return n.to(torch.bfloat16), (n * c).to(torch.bfloat16)


def rms(t):
    return float(t.double().pow(2).mean().sqrt())


def elementwise(V, K, c):
    vt = V.float()[..., UNROT].double()
    vs = V.to(E5M2).float()[..., UNROT].double()
    kp = K.to(E5M2).float()[..., UNROT].double()
    vd = kp / c
    nz = vt.abs() > 0
    vr = rms(vt)
    return dict(
        elements=int(vt.numel()), v_true_rms=vr,
        stock_rel_err_rms=rms(((vs - vt) / vt.abs())[nz]), derived_rel_err_rms=rms(((vd - vt) / vt.abs())[nz]),
        stock_rel_err_max=float(((vs - vt) / vt.abs())[nz].abs().max()),
        derived_rel_err_max=float(((vd - vt) / vt.abs())[nz].abs().max()),
        stock_abs_err_rms_over_v_rms=rms(vs - vt) / vr, derived_abs_err_rms_over_v_rms=rms(vd - vt) / vr,
        derived_minus_stock_rms_over_v_rms=rms(vd - vs) / vr,
        frac_derived_equals_stock_exactly=float((vd == vs).double().mean()),
        frac_k_subnormal_or_zero=float((kp.abs() < 2.0**-14).double().mean()),
        frac_k_zero_v_nonzero=float(((kp == 0) & (vs != 0)).double().mean()),
        k_eq_bf16_cV_frac=float((K.float()[..., UNROT] == (V.float()[..., UNROT] * c).to(torch.bfloat16).float()).float().mean()),
    )


res = dict(checkpoint=M, layers=[])
for layer in (29, 59):
    pre = f"model.language_model.layers.{layer}"
    c = float(tensor(pre + ".self_attn.k_norm.weight").float()[0])
    w_in = tensor(pre + ".input_layernorm.weight").float().to(DEV)
    Wk = awq_dequant(pre + ".self_attn.k_proj")
    row = dict(layer=layer, c=c, k_proj_shape=list(Wk.shape))
    # (a) random hidden states through the real pre-norm (Gemma RMSNorm: x * rsqrt(mean x^2 + eps) * weight)
    g = torch.Generator(device=DEV).manual_seed(layer)
    h = torch.randn((4096, Wk.shape[0]), generator=g, device=DEV)
    x = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w_in).to(torch.bfloat16)
    V, K = build(x, Wk, c)
    row["random_hidden_states"] = dict(rows=4096, **elementwise(V, K, c))
    # (b) the server's real qkv_proj input
    if CAP:
        for f in sorted(glob.glob(os.path.join(CAP, f"hid-*-L{layer}.pt"))):
            pid = int(re.search(r"hid-(\d+)-", f).group(1))
            hd = torch.load(f, map_location="cpu")
            x = hd["hidden_bf16"].to(DEV)
            V, K = build(x, Wk, c)
            r = dict(pid=pid, rows=int(x.shape[0]), rows_in_server_batch=hd["rows_in_batch"],
                     server_k_norm_w_uniform=bool((hd["k_norm_w"] == hd["k_norm_w"][0]).all()),
                     server_k_norm_w0=float(hd["k_norm_w"].float()[0]), server_k_norm_eps=hd["k_norm_eps"],
                     server_v_norm_eps=hd["v_norm_eps"], server_v_norm_with_scale=hd["v_norm_with_scale"],
                     server_num_kv_heads=hd["num_kv_heads"], rope=hd["rope"], **elementwise(V, K, c))
            # compare with the V the server computed for the same rows (first capture chunk of this pid)
            caps = sorted(glob.glob(os.path.join(CAP, f"cap-{pid}-L{layer}-*.pt")))
            if caps:
                sv = torch.load(caps[0], map_location="cpu")["v_bf16"][: x.shape[0]].to(DEV).float()  # [n, 2, 512]
                best = None
                for h0 in range(0, V.shape[1], sv.shape[1]):
                    mine = V[:, h0 : h0 + sv.shape[1]].float()
                    cos = torch.nn.functional.cosine_similarity(mine.flatten(1), sv.flatten(1), dim=-1)
                    rel = float((mine - sv).norm() / sv.norm())
                    cand = dict(kv_heads=[h0, h0 + sv.shape[1] - 1], cos_mean=float(cos.mean()), cos_min=float(cos.min()), rel_l2=rel,
                                frac_bf16_identical=float((mine == sv).float().mean()))
                    if best is None or cand["rel_l2"] < best["rel_l2"]:
                        best = cand
                r["rebuilt_V_vs_server_V"] = best
            row.setdefault("real_hidden_states", []).append(r)
    res["layers"].append(row)
    print(json.dumps(row)[:1500], flush=True)
    del Wk
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
