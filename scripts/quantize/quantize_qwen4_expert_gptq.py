#!/usr/bin/env python3
"""Activation-aware INT4 for Qwen4's routed experts (issue #60): quantizer core + per-layer held-out smoke.

The served community checkpoint rounds each expert matrix on its own (data-free, symmetric INT4, group 32, clip
searched on the weight MSE; mean relative weight error 9 %). This rounds against what the experts actually see:
the captures of `qwen4_collect_moe_inputs.py` (block input rows + routing) give, per expert, the Gram of its
gate/up input and of the gate*up product feeding down_proj; GPTQ error feedback (Frantar et al.) then rounds each
matrix so the error it leaves is small in the directions those inputs occupy. Same output grid as the served
format — symmetric, q in [-8, 7], one scale per (row, 32 input columns) — so a build is a drop-in swap.

Two lessons carried over from the Flint calibrator (`quantize_flint_awq_calib.py`), both about 256-expert layers
where one expert sees few tokens: the expert's gate/up Gram is shrunk toward the layer-wide input Gram
(trace-matched) and damped at 10 %, and down_proj is damped heavily; without them GPTQ fits the thin Gram and
loses to plain rounding on held-out text.

    # held-out comparison on one captured layer (CPU is fine for a smoke):
    python scripts/quantize/quantize_qwen4_expert_gptq.py smoke --capture /data/tmp/qwen4-calib/smoke --layer 1

The `smoke` report is the relative error of the routed-experts output on held-out samples, per arm.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_reference import Checkpoint, bf16  # noqa: E402

GROUP = 32
QMIN, QMAX = -8, 7
CLIPS = (1.07, 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)


def group_scales(W: torch.Tensor, diag: torch.Tensor | None = None) -> torch.Tensor:
    """Per-(row, group) scale [B, out, in/GROUP] minimising the (optionally column-weighted) squared error of
    symmetric rounding over a clip grid. W [B, out, in] fp32; diag [B, in] = Gram diagonal or None."""
    B, out, inn = W.shape
    Wg = W.reshape(B, out, inn // GROUP, GROUP)
    wt = None if diag is None else (diag / diag.mean(1, keepdim=True)).reshape(B, 1, inn // GROUP, GROUP)
    base = Wg.abs().amax(-1).clamp_min(1e-8) / 7.5
    best_err = torch.full_like(base, float("inf"))
    best = base.clone()
    for c in CLIPS:
        s = base * c
        q = torch.clamp(torch.round(Wg / s[..., None]), QMIN, QMAX) * s[..., None]
        e = (q - Wg) ** 2
        err = (e if wt is None else e * wt).sum(-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best = torch.where(better, s, best)
    return best.to(torch.bfloat16).float()  # the served scales are bf16: round on the grid that gets stored


def rtn(W: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    s = scales.repeat_interleave(GROUP, dim=-1)
    return torch.clamp(torch.round(W / s), QMIN, QMAX) * s


def hinv_upper(H: torch.Tensor, percdamp: float) -> torch.Tensor:
    """Upper Cholesky factor of (H + damp I)^-1, batched; escalates damping per failing element."""
    out = torch.empty_like(H)
    dmean = H.diagonal(dim1=1, dim2=2).mean(1)
    todo = torch.arange(H.shape[0], device=H.device)
    for frac in (percdamp, percdamp * 10, 1.0, 10.0):
        if todo.numel() == 0:
            break
        Hd = H[todo].double()
        Hd.diagonal(dim1=1, dim2=2).add_((frac * dmean[todo].double())[:, None])
        L, info = torch.linalg.cholesky_ex(Hd)
        ok = info == 0
        if ok.any():
            U, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L[ok]), upper=True)
            good = info2 == 0
            sel = todo[ok][good]
            out[sel] = U[good].to(H.dtype)
            done = torch.zeros(todo.numel(), dtype=torch.bool, device=H.device)
            done[ok.nonzero().flatten()[good]] = True
            todo = todo[~done]
    if todo.numel():
        raise RuntimeError(f"{todo.numel()} Grams not factorizable")
    return out


def gptq(W: torch.Tensor, G: torch.Tensor, percdamp: float, block: int = 128) -> torch.Tensor:
    """GPTQ with static per-(row, group) scales, batched over B matrices. W [B, out, in], G [B, in, in].
    Columns are visited in descending Gram-diagonal order; the scales come from the unpermuted weights, so the
    result stays on the served grid. Returns (dequantized weights, per-group scales [B, out, in/GROUP])."""
    B, out, inn = W.shape
    diag = G.diagonal(dim1=1, dim2=2)
    dead = diag <= 0
    # A column the calibration never excited is unobserved, not unused: weight it like an average column for the
    # scale search and leave it uncorrelated below, which rounds it to nearest (zeroing it would prune it).
    live_mean = diag.sum(1, keepdim=True) / (~dead).sum(1, keepdim=True).clamp_min(1)
    gscales = group_scales(W, torch.where(dead, torch.where(live_mean > 0, live_mean, 1.0), diag))
    scales = gscales.repeat_interleave(GROUP, dim=-1)                     # [B, out, in]
    G = G.clone()
    G.diagonal(dim1=1, dim2=2)[dead] = 1.0
    W = W.clone()
    perm = torch.argsort(G.diagonal(dim1=1, dim2=2), dim=1, descending=True)   # [B, in]
    Wp = torch.gather(W, 2, perm[:, None, :].expand(B, out, inn))
    Sp = torch.gather(scales, 2, perm[:, None, :].expand(B, out, inn))
    Gp = torch.gather(torch.gather(G, 1, perm[:, :, None].expand(B, inn, inn)), 2, perm[:, None, :].expand(B, inn, inn))
    U = hinv_upper(Gp, percdamp)
    del Gp
    Q = torch.empty_like(Wp)
    for i1 in range(0, inn, block):
        i2 = min(i1 + block, inn)
        W1 = Wp[:, :, i1:i2].clone()
        Err = torch.empty_like(W1)
        for j in range(i2 - i1):
            w = W1[:, :, j]
            d = U[:, i1 + j, i1 + j]
            q = torch.clamp(torch.round(w / Sp[:, :, i1 + j]), QMIN, QMAX) * Sp[:, :, i1 + j]
            Q[:, :, i1 + j] = q
            err = (w - q) / d[:, None]
            W1[:, :, j:] -= err[:, :, None] * U[:, i1 + j, i1 + j:i2][:, None, :]
            Err[:, :, j] = err
        if i2 < inn:
            Wp[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    inv = torch.argsort(perm, dim=1)
    return torch.gather(Q, 2, inv[:, None, :].expand(B, out, inn)), gscales


def batched(fn, W: torch.Tensor, G: torch.Tensor, chunk: int, **kw):
    """fn over chunks of the batch; concatenates each returned tensor (fn returns a tuple)."""
    parts = [fn(W[i:i + chunk], G[i:i + chunk], **kw) for i in range(0, W.shape[0], chunk)]
    return tuple(torch.cat(x) for x in zip(*parts))


def routed_out(x, idx, w, Wgu, Wd, experts):
    """Routed-experts output [N, H] over rows x with routing (idx, w); Wgu [E, 2I, H], Wd [E, H, I]."""
    out = torch.zeros_like(x)
    for n, e in enumerate(experts):
        rows, pos = torch.where(idx == e)
        if rows.numel() == 0:
            continue
        g, u = (x[rows] @ Wgu[n].T).chunk(2, dim=-1)
        out.index_add_(0, rows, ((torch.nn.functional.silu(g) * u) @ Wd[n].T) * w[rows, pos][:, None])
    return out


def smoke(a) -> None:
    torch.set_grad_enabled(False)
    cap = torch.load(os.path.join(a.capture, f"layer{a.layer:02d}.pt"))
    meta = json.load(open(os.path.join(a.capture, "meta.json")))
    x, idx, w, smp = cap["x"].float(), cap["idx"].long(), cap["w"].float(), cap["sample"].long()
    n_s = int(smp.max()) + 1
    held = smp >= n_s - max(2, n_s // 4)
    xc, ic, wc = x[~held], idx[~held], w[~held]
    xh, ih, wh = x[held], idx[held], w[held]
    counts = torch.bincount(ic.flatten(), minlength=256)
    experts = torch.argsort(counts, descending=True)[: a.experts].tolist() if a.experts else list(range(256))
    print(f"layer {a.layer}: {xc.shape[0]} calibration / {xh.shape[0]} held-out tokens; expert rows min/median/max "
          f"{int(counts.min())}/{int(counts.median())}/{int(counts.max())}; quantizing {len(experts)} experts", flush=True)
    ck = Checkpoint(meta["base"])
    p = f"model.language_model.layers.{a.layer}.mlp.experts."
    gu_mm, d_mm = ck.memmap(p + "gate_up_proj"), ck.memmap(p + "down_proj")
    Wgu = torch.stack([bf16(gu_mm[e]).float() for e in experts])   # [E, 2I, H]
    Wd = torch.stack([bf16(d_mm[e]).float() for e in experts])     # [E, H, I]
    E, H = len(experts), x.shape[1]
    Gs = (xc.T @ xc) / xc.shape[0]                                  # layer-wide input Gram
    Ge = torch.empty(E, H, H)
    Gd = torch.empty(E, Wd.shape[2], Wd.shape[2])
    has = torch.zeros(E, dtype=torch.bool)
    for n, e in enumerate(experts):
        rows, pos = torch.where(ic == e)
        if rows.numel() < a.min_tokens:
            Ge[n] = Gs
            Gd[n] = torch.eye(Wd.shape[2])
            continue
        xe = xc[rows]
        ge = (xe.T @ xe) / rows.numel()
        tr = ge.diagonal().sum() / Gs.diagonal().sum()
        Ge[n] = ge + a.shrink * tr * Gs
        g, u = (xe @ Wgu[n].T).chunk(2, dim=-1)
        mid = torch.nn.functional.silu(g) * u * wc[rows, pos][:, None]
        Gd[n] = (mid.T @ mid) / rows.numel()
        has[n] = True
    print(f"  Grams built ({int(has.sum())}/{E} experts with >= {a.min_tokens} tokens)", flush=True)
    ref = routed_out(xh, ih, wh, Wgu, Wd, experts)
    den = (ref ** 2).sum()

    def report(name, Qgu, Qd, t0):
        err = ((routed_out(xh, ih, wh, Qgu, Qd, experts) - ref) ** 2).sum() / den
        werr = (((Qgu - Wgu) ** 2).sum() / (Wgu ** 2).sum()).sqrt()
        print(f"  {name:<34} held-out output err {err.sqrt():.4f}   gate/up weight err {werr:.4f}   {time.time() - t0:.0f} s", flush=True)
        return float(err.sqrt())

    res = {}
    t0 = time.time()
    rgu, rd = rtn(Wgu, group_scales(Wgu)), rtn(Wd, group_scales(Wd))
    res["rtn"] = report("RTN (weight-MSE clip, as served)", rgu, rd, t0)
    t0 = time.time()
    cgu = rtn(Wgu, group_scales(Wgu, Ge.diagonal(dim1=1, dim2=2)))
    cd = rtn(Wd, group_scales(Wd, Gd.diagonal(dim1=1, dim2=2)))
    res["clip"] = report("RTN (Gram-diagonal clip)", cgu, cd, t0)
    t0 = time.time()
    qgu, _ = batched(gptq, Wgu, Ge, a.chunk, percdamp=a.percdamp)
    res["gptq_gu"] = report("GPTQ gate/up, RTN down", qgu, rd, t0)
    t0 = time.time()
    qd = rd.clone()
    hi = has.nonzero().flatten()
    if hi.numel():
        qd[hi] = batched(gptq, Wd[hi], Gd[hi], a.chunk, percdamp=a.down_percdamp)[0]
    res["gptq"] = report("GPTQ gate/up + down", qgu, qd, t0)
    if a.out:
        json.dump({"layer": a.layer, "calib_tokens": int(xc.shape[0]), "heldout_tokens": int(xh.shape[0]),
                   "experts": len(experts), "args": {k: v for k, v in vars(a).items() if k != "fn"}, "heldout_output_err": res},
                  open(a.out, "w"), indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--capture", required=True)
    s.add_argument("--layer", type=int, default=1)
    s.add_argument("--experts", type=int, default=0, help="only the N most-routed experts (0 = all 256)")
    s.add_argument("--min-tokens", type=int, default=64)
    s.add_argument("--shrink", type=float, default=1.0, help="expert Gram += shrink * trace-matched layer Gram")
    s.add_argument("--percdamp", type=float, default=0.1)
    s.add_argument("--down-percdamp", type=float, default=1.0)
    s.add_argument("--chunk", type=int, default=32)
    s.add_argument("--out")
    s.set_defaults(fn=smoke)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
