#!/usr/bin/env python
"""Part 1: what the checkpoint says about K = w * V on the full-attention layers of gemma4-31b.

Reads only the small tensors (k_norm / q_norm weights) of the 10 full-attention layers plus the
safetensors index, and probes torch's bf16 -> float8_e5m2 cast (the cast MHATokenToKVPool.set_kv_buffer
applies to both K and V). CPU only. Writes weights.json next to this file.
"""

import json
import os
import re
import sys

import torch
from safetensors import safe_open

M = sys.argv[1] if len(sys.argv) > 1 else "/home/letsrtfm/AI/models/hf-mattbucci/gemma-4-31B-AWQ"
DRAFT = "/home/letsrtfm/AI/models/drafts/gemma-4-31B-it-assistant"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json")

cfg = json.load(open(os.path.join(M, "config.json")))
tc = cfg["text_config"]
idx = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
full = [i for i, t in enumerate(tc["layer_types"]) if t == "full_attention"]
D = tc["global_head_dim"]
prf = tc["rope_parameters"]["full_attention"]["partial_rotary_factor"]
rot = int(D * prf)  # get_rope: rotary_dim = int(head_dim * partial_rotary_factor)
angles = rot // 2  # Gemma4RotaryEmbedding.rope_angles
dims = torch.arange(D)
rot_mask = (dims < angles) | ((dims >= D // 2) & (dims < D // 2 + angles))
assert int(rot_mask.sum()) == rot

res = dict(
    checkpoint=M,
    attention_k_eq_v=tc["attention_k_eq_v"],
    full_attention_layers=full,
    global_head_dim=D,
    num_global_key_value_heads=tc.get("num_global_key_value_heads"),
    rms_norm_eps=tc["rms_norm_eps"],
    rope_full_attention=tc["rope_parameters"]["full_attention"],
    rotated_dims=f"[0,{angles}) and [{D // 2},{D // 2 + angles})",
    n_rotated=rot,
    n_unrotated=D - rot,
    quantization_config={k: v for k, v in cfg.get("quantization_config", {}).items() if k != "modules_to_not_convert"},
)

# --- which projections exist -------------------------------------------------------------------
lm = "model.language_model.layers."
has_v = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in idx if k.startswith(lm) and ".v_proj." in k})
has_k = sorted({int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in idx if k.startswith(lm) and ".k_proj." in k})
res["layers_with_v_proj"] = len(has_v)
res["layers_with_k_proj"] = len(has_k)
res["full_layers_with_v_proj"] = [i for i in full if i in has_v]
res["v_norm_keys_in_checkpoint"] = [k for k in idx if "v_norm" in k]
res["k_proj_tensors_layer59"] = sorted(k.split("self_attn.")[1] for k in idx if f"{lm}59.self_attn.k_proj" in k)

# the assistant: which attention tensors does it ship?
import struct

with open(os.path.join(DRAFT, "model.safetensors"), "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
dcfg = json.load(open(os.path.join(DRAFT, "config.json")))["text_config"]
res["assistant"] = dict(
    attention_k_eq_v=dcfg["attention_k_eq_v"],
    layer_types=dcfg["layer_types"],
    num_kv_shared_layers=dcfg["num_kv_shared_layers"],
    self_attn_tensor_kinds=sorted({k.split("self_attn.")[1] for k in hdr if "self_attn." in k}),
    note="no k_proj / v_proj / k_norm at all: every layer reads the target's KV (full layer -> target layer 59)",
)

# --- k_norm weights ----------------------------------------------------------------------------
E5M2_MIN_NORMAL = 2.0**-14
E5M2_MIN_SUB = 2.0**-16
handles = {}


def tensor(name):
    fn = idx[name]
    if fn not in handles:
        handles[fn] = safe_open(os.path.join(M, fn), "pt")
    return handles[fn].get_tensor(name)


rows = []
for li in full:
    w = tensor(f"{lm}{li}.self_attn.k_norm.weight")
    wq = tensor(f"{lm}{li}.self_attn.q_norm.weight")
    assert w.shape == (D,), w.shape
    wf = w.float()
    u = wf[~rot_mask]
    r = wf[rot_mask]
    a = u.abs()
    q = torch.quantile(a, torch.tensor([0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]))
    rows.append(dict(
        layer=li, dtype=str(w.dtype),
        unrot_min_abs=float(a.min()), unrot_argmin_dim=int(dims[~rot_mask][a.argmin()]),
        unrot_p1_abs=float(q[2]), unrot_p5_abs=float(q[3]), unrot_median_abs=float(q[5]), unrot_p95_abs=float(q[7]),
        unrot_max_abs=float(a.max()),
        unrot_lt_0p05=int((a < 0.05).sum()), unrot_lt_0p01=int((a < 0.01).sum()), unrot_lt_1e3=int((a < 1e-3).sum()),
        unrot_zero=int((a == 0).sum()),
        unrot_negative=int((u < 0).sum()), unrot_positive=int((u > 0).sum()),
        # |K| = |w| * |n| with n ~ unit RMS: how small must |n| be for K to fall under the e5m2 normal range?
        n_at_e5m2_min_normal_for_min_w=float(E5M2_MIN_NORMAL / a.min()) if a.min() > 0 else None,
        rot_min_abs=float(r.abs().min()), rot_median_abs=float(r.abs().median()), rot_max_abs=float(r.abs().max()),
        rot_negative=int((r < 0).sum()),
        q_norm_median_abs=float(wq.float().abs().median()),
    ))
    print(json.dumps(rows[-1]))
res["k_norm"] = rows

# --- torch's bf16 -> e5m2 cast: rounding mode and range ------------------------------------------
x = torch.tensor([1.0, 1.124, 1.126, 1.25, 1.374, 1.376, 1.5, 1.624, 1.626, 1.75, 1.874, 1.876,
                  -1.124, -1.126, 6.0e-5, 3.0e-5, 1.6e-5, 7.0e-6, 60000.0, 70000.0], dtype=torch.bfloat16)
y = x.to(torch.float8_e5m2).float()
res["e5m2_cast_probe"] = dict(inputs_bf16=[float(v) for v in x.float()], outputs=[float(v) for v in y],
                              note="2 mantissa bits: representable 1, 1.25, 1.5, 1.75 per binade")
print("e5m2 cast probe:", list(zip([round(float(v), 6) for v in x.float()], [float(v) for v in y])))
g = torch.Generator().manual_seed(0)
z = torch.randn(1_000_000, generator=g).to(torch.bfloat16)
zf = z.float()
ze = z.to(torch.float8_e5m2).float()
rel = (ze - zf) / zf
res["e5m2_cast_gaussian"] = dict(
    rel_err_mean=float(rel.mean()), rel_err_rms=float(rel.pow(2).mean().sqrt()), rel_err_max_abs=float(rel.abs().max()),
    frac_rounded_up_in_magnitude=float((ze.abs() > zf.abs()).float().mean()),
    frac_exact=float((ze == zf).float().mean()),
)
print("gaussian:", res["e5m2_cast_gaussian"])
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
