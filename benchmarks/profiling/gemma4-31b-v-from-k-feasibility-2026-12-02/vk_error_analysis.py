#!/usr/bin/env python
"""Part 2: numerical error of V derived from K, on K / V captured from the live server (capture_hook/).

For each captured full-attention layer and TP rank:

  V_true    = the bf16 V the model computed (what a bf16 KV cache would hold)
  V_stock   = the e5m2 bytes the pool holds for V
  V_derived = (e5m2 bytes the pool holds for K) / c on the 384 unrotated dims, V_stock on the 128 rotated

  A. elementwise on the 384 dims: relative and absolute error of V_stock and V_derived against V_true, and of
     V_derived against V_stock; underflow counts.
  B. attention output o = sum_j p_j V_j for real queries (the last rows of every prefill chunk, as rotated by
     the server) over all earlier keys, p = softmax(q . K_pool): o_stock and o_derived against o_true and
     against each other.

usage: vk_error_analysis.py <capture-dir> <out.json>     (one GPU; float64 on the device)
"""

import glob
import json
import os
import re
import sys
from collections import defaultdict

import torch

CAP, OUT = sys.argv[1], sys.argv[2]
DEV = "cuda:0"
E5M2 = torch.float8_e5m2
d = torch.arange(512, device=DEV)
ROT = (d < 64) | ((d >= 256) & (d < 320))
UNROT = ~ROT
MIN_NORMAL = 2.0**-14


def q_(x, qs=(0.5, 0.9, 0.99, 0.999)):
    x = x.flatten().float()
    if x.numel() > 4_000_000:
        x = x[torch.randperm(x.numel(), device=x.device)[:4_000_000]]
    v = torch.quantile(x, torch.tensor(qs, device=x.device))
    return {f"p{str(q * 100).rstrip('0').rstrip('.')}": float(t) for q, t in zip(qs, v)}


def rms(x):
    return float(x.double().pow(2).mean().sqrt())


files = sorted(glob.glob(os.path.join(CAP, "cap-*.pt")))
groups = defaultdict(list)
for f in files:
    m = re.search(r"cap-(\d+)-L(\d+)-(\d+)\.pt", f)
    groups[(int(m.group(2)), int(m.group(1)))].append((int(m.group(3)), f))
hook = []
for f in glob.glob(os.path.join(CAP, "hook-*.jsonl")):
    hook += [json.loads(l) for l in open(f)]
C = {}
for h in hook:
    if "c" in h:
        C.update({int(k): float(v) for k, v in h["c"].items()})

res = dict(capture_dir=CAP, request=json.load(open(os.path.join(CAP, "request.json"))) if os.path.exists(os.path.join(CAP, "request.json")) else None,
           hook_errors=[h for h in hook if "hook_error" in h], c=C, layers=[])
if res["request"]:
    res["request"].pop("text", None)
pids = sorted({p for _, p in groups})

for (layer, pid), fl in sorted(groups.items()):
    fl.sort()
    chunks = [torch.load(f, map_location="cpu") for _, f in fl]
    stats = [c["stats"] for c in chunks]
    c = C[layer]
    V = torch.cat([x["v_bf16"] for x in chunks]).to(DEV)  # [N, 2, 512] bf16
    Kp = torch.cat([x["pool_k_u8"] for x in chunks]).to(DEV).view(E5M2)
    Vp = torch.cat([x["pool_v_u8"] for x in chunks]).to(DEV).view(E5M2)
    N = V.shape[0]
    row = dict(layer=layer, rank=pids.index(pid), pid=pid, c=c, rows=N, kv_heads=V.shape[1], chunks=len(chunks),
               chunk_rows=[s["rows"] for s in stats])
    # --- what the hook measured on the server -----------------------------------------------------
    row["server_checks"] = dict(
        pool_dtype=stats[0].get("pool_dtype"), k_dtype=stats[0].get("k_dtype"), v_dtype=stats[0].get("v_dtype"),
        pool_k_equals_torch_cast_min=min(s["pool_k_equals_torch_cast"] for s in stats),
        pool_v_equals_torch_cast_min=min(s["pool_v_equals_torch_cast"] for s in stats),
        slots_sequential_every_chunk=all(s["loc_sequential"] for s in stats),
        unrot_k_eq_bf16_cV_frac_min=min(s["unrot_k_eq_bf16_cV_frac"] for s in stats),
        unrot_k_vs_cV_rel_max=max(s["unrot_k_vs_cV_rel_max"] for s in stats),
        unrot_k_vs_cV_rel_rms_max=max(s["unrot_k_vs_cV_rel_rms"] for s in stats),
        rot_k_eq_bf16_cV_frac_max=max(s["rot_k_eq_bf16_cV_frac"] for s in stats),
        rot_k_vs_cV_rel_rms_min=min(s["rot_k_vs_cV_rel_rms"] for s in stats),
        v_rms=[min(s["v_rms"] for s in stats), max(s["v_rms"] for s in stats)],
        v_abs_max=max(s["v_abs_max"] for s in stats), k_abs_max=max(s["k_abs_max"] for s in stats),
    )
    # --- A. elementwise, 384 unrotated dims -----------------------------------------------------------
    vt = V.float()[..., UNROT].double()
    vs = Vp.float()[..., UNROT].double()
    kp = Kp.float()[..., UNROT].double()
    vd = kp / c
    nz = vt.abs() > 0
    e_s = ((vs - vt) / vt.abs())[nz]
    e_d = ((vd - vt) / vt.abs())[nz]
    nzs = vs.abs() > 0
    e_ds = ((vd - vs) / vs.abs())[nzs]
    vr = rms(vt)
    A = dict(
        elements=int(vt.numel()), v_true_rms=vr,
        v_true_abs_quantiles=q_(vt.abs(), (0.001, 0.01, 0.5, 0.99, 0.999)),
        stock_rel_err=dict(rms=rms(e_s), mean=float(e_s.mean()), max_abs=float(e_s.abs().max()), **q_(e_s.abs())),
        derived_rel_err=dict(rms=rms(e_d), mean=float(e_d.mean()), max_abs=float(e_d.abs().max()), **q_(e_d.abs())),
        derived_vs_stock_rel=dict(rms=rms(e_ds), mean=float(e_ds.mean()), max_abs=float(e_ds.abs().max()), **q_(e_ds.abs())),
        stock_abs_err_rms_over_v_rms=rms(vs - vt) / vr,
        derived_abs_err_rms_over_v_rms=rms(vd - vt) / vr,
        derived_minus_stock_rms_over_v_rms=rms(vd - vs) / vr,
        err_correlation_stock_derived=float(torch.corrcoef(torch.stack([(vs - vt).flatten()[:8_000_000], (vd - vt).flatten()[:8_000_000]]))[0, 1]),
        frac_derived_equals_stock_exactly=float((vd == vs).double().mean()),
        frac_derived_within_1e3_of_stock=float((((vd - vs).abs() <= 1e-3 * vs.abs()) | (vd == vs)).double().mean()),
        frac_k_subnormal_or_zero=float((kp.abs() < MIN_NORMAL).double().mean()),
        frac_k_zero_v_nonzero=float(((kp == 0) & (vs != 0)).double().mean()),
        frac_v_stock_subnormal_or_zero=float((vs.abs() < MIN_NORMAL).double().mean()),
        frac_v_true_below_e5m2_k_normal_range=float((vt.abs() < MIN_NORMAL / c).double().mean()),
    )
    # per-dim error RMS relative to that dim's RMS
    pd_s = ((vs - vt).pow(2).mean((0, 1)) / vt.pow(2).mean((0, 1))).sqrt()
    pd_d = ((vd - vt).pow(2).mean((0, 1)) / vt.pow(2).mean((0, 1))).sqrt()
    A["per_dim_abs_err_rms_over_dim_rms"] = dict(
        stock=dict(min=float(pd_s.min()), median=float(pd_s.median()), max=float(pd_s.max())),
        derived=dict(min=float(pd_d.min()), median=float(pd_d.median()), max=float(pd_d.max())),
        worst_ratio_derived_over_stock=float((pd_d / pd_s).max()), best_ratio=float((pd_d / pd_s).min()),
    )
    row["elementwise_384"] = A
    del vt, vs, kp, vd, e_s, e_d, e_ds

    # --- B. attention outputs for real queries ------------------------------------------------------
    Kf = Kp.float().double()  # keys as a pool read sees them
    Vt = V.float().double()
    Vs = Vp.float().double()
    Vd = torch.where(UNROT, Kf / c, Vs)
    g = None
    acc = defaultdict(list)
    start = 0
    for x in chunks:
        n = x["stats"]["rows"]
        q = x["q_last_bf16"].to(DEV).double()  # [r, 16, 512]: the last r rows of this chunk
        r = q.shape[0]
        first = start + n - r  # global index of the first query row
        start += n
        g = q.shape[1] // V.shape[1]
        rows_idx = torch.arange(first, first + r, device=DEV)
        for h in range(V.shape[1]):
            qh = q[:, h * g : (h + 1) * g]  # [r, g, 512]
            lim = first + r
            logits = torch.einsum("rgd,nd->rgn", qh, Kf[:lim, h])
            causal = torch.arange(lim, device=DEV)[None, :] <= rows_idx[:, None]
            logits = logits.masked_fill(~causal[:, None, :], float("-inf"))
            p = torch.softmax(logits, dim=-1)
            del logits
            ot, os_, od = p @ Vt[:lim, h], p @ Vs[:lim, h], p @ Vd[:lim, h]
            nt = ot.norm(dim=-1)
            acc["stock_vs_true"].append(((os_ - ot).norm(dim=-1) / nt).flatten())
            acc["derived_vs_true"].append(((od - ot).norm(dim=-1) / nt).flatten())
            acc["derived_vs_stock"].append(((od - os_).norm(dim=-1) / os_.norm(dim=-1)).flatten())
            # the same on the 384 dims alone
            ntu = ot[..., UNROT].norm(dim=-1)
            acc["stock_vs_true_384"].append(((os_ - ot)[..., UNROT].norm(dim=-1) / ntu).flatten())
            acc["derived_vs_true_384"].append(((od - ot)[..., UNROT].norm(dim=-1) / ntu).flatten())
            acc["cos_err_stock_err_derived"].append(torch.nn.functional.cosine_similarity(
                (os_ - ot)[..., UNROT], (od - ot)[..., UNROT], dim=-1).flatten())
            acc["n_eff"].append((1.0 / p.pow(2).sum(-1)).flatten())
            acc["p_max"].append(p.max(-1).values.flatten())
            acc["context"].append((rows_idx[:, None] + 1).expand(r, g).flatten().double())
            acc["o_true_rms"].append(ot.pow(2).mean(-1).sqrt().flatten())
            del p
    B = dict(query_rows=int(sum(x["q_last_bf16"].shape[0] for x in chunks)), q_heads=int(g * V.shape[1]),
             samples=int(torch.cat(acc["n_eff"]).numel()),
             context_min=int(torch.cat(acc["context"]).min()), context_max=int(torch.cat(acc["context"]).max()))
    for k in ("stock_vs_true", "derived_vs_true", "derived_vs_stock", "stock_vs_true_384", "derived_vs_true_384"):
        t = torch.cat(acc[k])
        B["rel_l2_" + k] = dict(mean=float(t.mean()), max=float(t.max()), **q_(t, (0.1, 0.5, 0.9, 0.99)))
    ratio = torch.cat(acc["derived_vs_true"]) / torch.cat(acc["stock_vs_true"])
    B["ratio_derived_err_over_stock_err"] = dict(mean=float(ratio.mean()), **q_(ratio, (0.1, 0.5, 0.9, 0.99)))
    B["frac_samples_derived_err_smaller"] = float((ratio < 1).double().mean())
    B["cos_between_the_two_errors_384"] = dict(mean=float(torch.cat(acc["cos_err_stock_err_derived"]).mean()),
                                               **q_(torch.cat(acc["cos_err_stock_err_derived"]), (0.1, 0.5, 0.9)))
    B["attention_n_eff"] = q_(torch.cat(acc["n_eff"]), (0.1, 0.5, 0.9))
    B["attention_p_max"] = q_(torch.cat(acc["p_max"]), (0.1, 0.5, 0.9))
    B["o_true_rms_per_dim"] = q_(torch.cat(acc["o_true_rms"]), (0.1, 0.5, 0.9))
    row["attention_output"] = B
    res["layers"].append(row)
    print(json.dumps(dict(layer=layer, rank=row["rank"], rows=N,
                          pool_eq_cast=(row["server_checks"]["pool_k_equals_torch_cast_min"], row["server_checks"]["pool_v_equals_torch_cast_min"]),
                          unrot_k_eq_cV=row["server_checks"]["unrot_k_eq_bf16_cV_frac_min"],
                          elem_stock=A["stock_abs_err_rms_over_v_rms"], elem_derived=A["derived_abs_err_rms_over_v_rms"],
                          elem_der_minus_stock=A["derived_minus_stock_rms_over_v_rms"], exact=A["frac_derived_equals_stock_exactly"],
                          o_stock=B["rel_l2_stock_vs_true"]["p50"], o_derived=B["rel_l2_derived_vs_true"]["p50"],
                          o_der_vs_stock=B["rel_l2_derived_vs_stock"]["p50"], n_eff=B["attention_n_eff"]["p50"])), flush=True)
    del V, Kp, Vp, Kf, Vt, Vs, Vd, chunks
    torch.cuda.empty_cache()

json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
