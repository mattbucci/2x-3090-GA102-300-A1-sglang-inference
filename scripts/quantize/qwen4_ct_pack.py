#!/usr/bin/env python3
"""compressed-tensors `pack-quantized` INT4 (symmetric, group 32) as the Qwen4 community checkpoint stores its
routed experts: per matrix `weight_packed` int32 [out, in/8], `weight_scale` bf16 [out, in/32], `weight_shape`
int64 [2]. q in [-8, 7] is stored offset by +8, eight nibbles per int32, lowest input column in the lowest nibble.

`verify` re-derives that convention from the served files instead of trusting it: it unpacks one expert of a layer,
checks the dequantized weight against the BF16 base (relative error ~0.09, the release's own figure) and that
re-packing reproduces the served bytes exactly.

    python scripts/quantize/qwen4_ct_pack.py verify --served ~/models-ext/Qwen4-35B-A3B-W4A16 \
        --base ~/models-ext/Qwen4-35B-A3B --layer 2 --expert 5
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

GROUP = 32


def pack(q: torch.Tensor) -> torch.Tensor:
    """q int [out, in] in [-8, 7] -> int32 [out, in/8]."""
    out, inn = q.shape
    u = (q.to(torch.int64) + 8).reshape(out, inn // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    v = (u << shifts).sum(-1)
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def unpack(p: torch.Tensor, inn: int) -> torch.Tensor:
    """int32 [out, in/8] -> int8 q [out, in] in [-8, 7]."""
    v = p.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    u = (v[..., None] >> shifts) & 0xF
    return (u.reshape(p.shape[0], -1)[:, :inn] - 8).to(torch.int8)


def quantize_to_tensors(Wq: torch.Tensor, scales: torch.Tensor) -> dict[str, torch.Tensor]:
    """Dequantized weights on the grid + their per-group scales -> the three served tensors."""
    out, inn = Wq.shape
    s = scales.to(torch.bfloat16)
    q = torch.round(Wq.float() / s.float().repeat_interleave(GROUP, dim=1)).clamp(-8, 7)
    return {"weight_packed": pack(q), "weight_scale": s, "weight_shape": torch.tensor([out, inn], dtype=torch.int64)}


def dequant(t: dict[str, torch.Tensor]) -> torch.Tensor:
    out, inn = t["weight_shape"].tolist()
    q = unpack(t["weight_packed"], inn).float()
    return q * t["weight_scale"].float().repeat_interleave(GROUP, dim=1)


def verify(a) -> None:
    from safetensors import safe_open
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from qwen4_reference import Checkpoint, bf16

    ck = Checkpoint(a.base)
    p = f"model.language_model.layers.{a.layer}.mlp.experts."
    gu = bf16(ck.memmap(p + "gate_up_proj")[a.expert]).float()
    dn = bf16(ck.memmap(p + "down_proj")[a.expert]).float()
    I = gu.shape[0] // 2
    base = {"gate_proj": gu[:I], "up_proj": gu[I:], "down_proj": dn}
    ok = True
    for fam, W in base.items():
        part = "down" if fam == "down_proj" else "gate_up"
        f = os.path.join(a.served, f"model-experts-l{a.layer:02d}-{part}.safetensors")
        with safe_open(f, "pt") as fh:
            t = {k: fh.get_tensor(f"{p}{a.expert}.{fam}.{k}") for k in ("weight_packed", "weight_scale", "weight_shape")}
        D = dequant(t)
        rel = float(((D - W) ** 2).sum().sqrt() / (W ** 2).sum().sqrt())
        out, inn = t["weight_shape"].tolist()
        q = unpack(t["weight_packed"], inn)
        same = torch.equal(pack(q), t["weight_packed"])
        rt = quantize_to_tensors(D, t["weight_scale"])
        same2 = torch.equal(rt["weight_packed"], t["weight_packed"])
        print(f"  {fam:<10} {tuple(W.shape)} q range [{int(q.min())}, {int(q.max())}]  rel err vs BF16 {rel:.4f}  "
              f"repack identical {same}  requantize identical {same2}")
        ok &= same and same2 and rel < 0.2
    print("VERIFY", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--served", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B-W4A16"))
    v.add_argument("--base", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B"))
    v.add_argument("--layer", type=int, default=2)
    v.add_argument("--expert", type=int, default=5)
    v.set_defaults(fn=verify)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
