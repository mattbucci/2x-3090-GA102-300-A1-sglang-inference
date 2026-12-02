#!/usr/bin/env python
"""Layer 29 has c = 2^-4 exactly, so pool K * 16 must equal pool V bit for bit on the 384 unrotated dims wherever
K did not underflow -- unless the K and V shards of the projection were not bit-identical before the norm.
Per capture chunk: mismatches among elements with |V_bf16| >= 2^-9 (K = V/16 is then a normal e5m2 number).
usage: raw_mismatch_layer29.py <capture-dir> <out.json>"""
import glob, json, re, sys
import torch

CAP, OUT = sys.argv[1], sys.argv[2]
d = torch.arange(512)
UNROT = ~((d < 64) | ((d >= 256) & (d < 320)))
out = []
for f in sorted(glob.glob(CAP + "/cap-*-L29-*.pt")):
    x = torch.load(f, map_location="cpu")
    st = x["stats"]
    v = x["v_bf16"].float()[..., UNROT]
    kp = x["pool_k_u8"].view(torch.float8_e5m2).float()[..., UNROT]
    vp = x["pool_v_u8"].view(torch.float8_e5m2).float()[..., UNROT]
    safe = v.abs() >= 2.0**-9
    bad = (kp * 16 != vp) & safe
    r = dict(pid=st["pid"], row_start=st["row_start"], rows=st["rows"], safe_elements=int(safe.sum()), mismatches=int(bad.sum()),
             mismatch_frac=float(bad.sum() / safe.sum()), server_k_eq_bf16_cV_frac=st["unrot_k_eq_bf16_cV_frac"])
    if bad.any():
        idx = bad.nonzero()
        r["rows_with_mismatch"] = int(idx[:, 0].unique().numel())
        r["dims_with_mismatch"] = int(idx[:, 2].unique().numel())
        r["per_head"] = [int((idx[:, 1] == h).sum()) for h in range(v.shape[1])]
        r["abs_diff_over_v_rms_max"] = float(((kp * 16 - vp).abs()[bad]).max() / v.pow(2).mean().sqrt())
        r["first_rows"] = idx[:, 0].unique()[:12].tolist()
    out.append(r)
    print(json.dumps(r))
json.dump(out, open(OUT, "w"), indent=1)
