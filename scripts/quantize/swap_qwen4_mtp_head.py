#!/usr/bin/env python3
"""Swap the MTP (multi-token-prediction draft) head of a Qwen4-35B-A3B W4A16 build (issue #53).

Qwen replaced the release's MTP head in commit e45bb952 ("Update MTP weights (1207)"): the
31 ``mtp.*`` tensors of shards 31-33 are new. The community INT4 build this box serves
(Nicolassuez/Qwen4-35B-A3B-W4A16) was made from the parent commit 849378c8, so it carries
the first head: 29 dense tensors in BF16 across ``model-bf16-000{12,13,14}`` and the 256
routed experts packed to INT4 in ``model-experts-mtp00-{gate_up,down}``.

This tool fetches only the head (HTTP range requests on the shards, no full download),
proves that the build's packing can be reproduced bit for bit from the first head, and
writes a copy of the build that carries the new head. CPU and network only.

Packing scheme of the build (its model card: "data-free round to nearest"), per matrix
[out, in], groups of 32 along ``in``:

  absmax = max |w| per group (float32 of the BF16 weight)
  for r in 1.0, 0.975, ... 0.75 (11 ratios):
      scale = bf16(absmax * r / 7)
      q     = clamp(round_half_even(w / scale), -8, 7)
      err   = sum((q * scale - w)^2)
  keep the first r with the lowest err (per group); all-zero groups get scale 1.0
  weight_scale  = scale, BF16, [out, in/32]
  weight_packed = compressed-tensors pack-quantized: (q + 8) as 4-bit fields, 8 per int32,
                  least significant first, [out, in/8]
  weight_shape  = [out, in], int64; no zero point (symmetric)

The release stores the experts fused: ``experts.gate_up_proj`` [256, 1024, 2048] holds the
gate rows first (0..511), then the up rows; ``experts.down_proj`` is [256, 2048, 512].
``validate`` checks all of this against the tensors on disk and exits non-zero when the
first head does not reproduce the build exactly.

Usage (env ``quant``; always ``PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4``):

  P=scripts/quantize/swap_qwen4_mtp_head.py
  python $P fetch --rev e45bb9529f2e6c3f4c2c91984926a3e1619f296d --out /var/tmp/issue53/mtp-new.safetensors
  python $P fetch --rev e45bb9529f2e6c3f4c2c91984926a3e1619f296d --parent --out /var/tmp/issue53/mtp-old.safetensors
  python $P validate --old /var/tmp/issue53/mtp-old.safetensors --new /var/tmp/issue53/mtp-new.safetensors
  python $P write --new /var/tmp/issue53/mtp-new.safetensors --out ~/models-ext/Qwen4-35B-A3B-W4A16-mtp1207
  python $P verify --new /var/tmp/issue53/mtp-new.safetensors --out ~/models-ext/Qwen4-35B-A3B-W4A16-mtp1207

``write`` never touches the source checkpoint: every file is an absolute symlink to it
except the five that hold ``mtp.*`` tensors, which are copied and patched in place (same
header, same offsets, only the ``mtp.*`` byte ranges change). ``verify`` re-reads the
result: header equality, non-mtp bytes equal to the source, mtp bytes equal to a fresh
packing of the new head.

The repository is public; if a request is refused (401 / 403) the token in ``$HF_TOKEN``
or ``--token-file`` (default ``~/.secrets/hf_token``) is sent to huggingface.co only. It
is never printed or written anywhere.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

REPO = "Qwen/Qwen4-35B-A3B"
NEW_REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CKPT = "/home/letsrtfm/AI/models/Qwen4-35B-A3B-W4A16"
EXPERTS = "mtp.layers.0.mlp.experts."
GROUP = 32
RATIOS = [1.0 - 0.025 * i for i in range(11)]
DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "F8_E4M3": 1, "U8": 1, "I8": 1}
CHUNK = 32 << 20


# ----------------------------------------------------------------------------- safetensors

def read_header(path):
    """(header dict without __metadata__, metadata, data base offset, raw header bytes)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        raw = f.read(n)
    h = json.loads(raw)
    meta = h.pop("__metadata__", None)
    return h, meta, 8 + n, raw


def load_tensor(path, hdr, base, name):
    import numpy as np
    import torch

    e = hdr[name]
    lo, hi = e["data_offsets"]
    np_dtype = {"BF16": np.int16, "I32": np.int32, "I64": np.int64, "F32": np.float32}[e["dtype"]]
    arr = np.fromfile(path, dtype=np_dtype, count=(hi - lo) // np.dtype(np_dtype).itemsize, offset=base + lo)
    t = torch.from_numpy(arr).reshape(e["shape"])
    return t.view(torch.bfloat16) if e["dtype"] == "BF16" else t


def tensor_bytes(t):
    import torch

    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return t.numpy().tobytes()


# ----------------------------------------------------------------------------- fetch

class Hub:
    def __init__(self, token_file):
        import requests

        self.s = requests.Session()
        self.s.headers["User-Agent"] = "python-requests"
        self.token_file = token_file
        self.auth = None

    def _token(self):
        tok = os.environ.get("HF_TOKEN")
        if not tok and self.token_file and os.path.exists(self.token_file):
            tok = Path(self.token_file).read_text().strip()
        if not tok:
            raise SystemExit("the hub refused the request and no token is available")
        return {"Authorization": "Bearer " + tok}

    def get(self, url, headers=None, stream=False):
        """GET on huggingface.co; requests drops Authorization on a redirect to another host."""
        h = dict(headers or {})
        r = self.s.get(url, headers={**h, **(self.auth or {})}, timeout=600, stream=stream)
        if r.status_code in (401, 403) and self.auth is None:
            self.auth = self._token()
            r = self.s.get(url, headers={**h, **self.auth}, timeout=600, stream=stream)
        r.raise_for_status()
        return r

    def range(self, url, lo, hi):
        r = self.get(url, {"Range": f"bytes={lo}-{hi - 1}"})
        if len(r.content) != hi - lo:
            raise IOError(f"asked {hi - lo} bytes, got {len(r.content)}")
        return r.content


def parent_of(hub, repo, rev):
    page = hub.get(f"https://huggingface.co/api/models/{repo}/commits/main").json()
    ids = [c["id"] for c in page]
    if rev not in ids or ids.index(rev) + 1 >= len(ids):
        raise SystemExit(f"{rev} (or its parent) is not on the first page of {repo}'s history")
    return ids[ids.index(rev) + 1]


def cmd_fetch(a):
    hub = Hub(a.token_file)
    rev = a.rev
    if a.parent:
        rev = parent_of(hub, a.repo, a.rev)
        print(f"parent of {a.rev[:8]} = {rev}")
    tree = hub.get(f"https://huggingface.co/api/models/{a.repo}/tree/{rev}?limit=1000").json()
    shards = sorted(x["path"] for x in tree if x["path"].endswith(".safetensors"))
    plan = []  # (name, dtype, shape, url, lo, hi)
    for s in shards:
        url = f"https://huggingface.co/{a.repo}/resolve/{rev}/{s}"
        (n,) = struct.unpack("<Q", hub.range(url, 0, 8))
        hdr = json.loads(hub.range(url, 8, 8 + n))
        hdr.pop("__metadata__", None)
        keys = [k for k in hdr if k.startswith("mtp.")]
        for k in keys:
            lo, hi = hdr[k]["data_offsets"]
            plan.append((k, hdr[k]["dtype"], hdr[k]["shape"], url, 8 + n + lo, 8 + n + hi))
        if keys:
            print(f"{s}: {len(keys)} mtp tensors")
    if not plan:
        raise SystemExit("no mtp.* tensors found")
    plan.sort(key=lambda p: p[0])
    header, off = {"__metadata__": {"format": "pt", "repo": a.repo, "revision": rev}}, 0
    for k, dt, shape, _, lo, hi in plan:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + hi - lo]}
        off += hi - lo
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for k, dt, shape, url, lo, hi in plan:
            for c in range(lo, hi, CHUNK):
                f.write(hub.range(url, c, min(hi, c + CHUNK)))
    os.replace(tmp, out)
    print(f"wrote {len(plan)} tensors, {off / 1e9:.2f} GB, revision {rev}, to {out}")


# ----------------------------------------------------------------------------- packing

def quantize(w, observer="clip-mse"):
    """BF16 [out, in] -> (q int8 in [-8, 7], scale bf16 [out, in/32]). See the module docstring."""
    import torch

    w = w.float()
    out, cols = w.shape
    g = w.reshape(out, cols // GROUP, GROUP)
    absmax = g.abs().amax(-1, keepdim=True)
    zero = absmax == 0
    best_q = best_s = best_e = None
    for r in RATIOS if observer == "clip-mse" else [1.0]:
        s = (absmax * r / 7.0).to(torch.bfloat16).float()
        s = torch.where(zero, torch.ones_like(s), s)
        q = torch.clamp(torch.round(g / s), -8, 7)
        e = ((q * s - g) ** 2).sum(-1, keepdim=True)
        if best_e is None:
            best_q, best_s, best_e = q, s, e
        else:
            better = e < best_e
            best_q = torch.where(better, q, best_q)
            best_s = torch.where(better, s, best_s)
            best_e = torch.where(better, e, best_e)
    return best_q.reshape(out, cols).to(torch.int8), best_s.squeeze(-1).to(torch.bfloat16)


def _ct_helpers():
    """compressed-tensors' own 4-bit packers (the module moved between releases)."""
    try:
        from compressed_tensors.compressors.pack_quantized import helpers
    except ImportError:
        from compressed_tensors.compressors.quantized_compressors import pack_quantized as helpers
    return helpers


def pack(q):
    """compressed-tensors pack-quantized layout (its own pack_to_int32, 4 bits)."""
    return _ct_helpers().pack_to_int32(q, 4)


def unpack(packed, shape):
    return _ct_helpers().unpack_from_int32(packed, 4, shape)


def expert_matrices(head_path):
    """Yield (per-expert name prefix, BF16 [out, in]) from a fetched head, in file order of use."""
    import torch

    hdr, _, base, _ = read_header(head_path)
    fused = {k: hdr[k]["shape"] for k in hdr if k.startswith(EXPERTS)}
    if set(fused) != {EXPERTS + "gate_up_proj", EXPERTS + "down_proj"}:
        raise SystemExit(f"unexpected expert tensors in {head_path}: {sorted(fused)}")
    for proj in ("gate_up_proj", "down_proj"):
        t = load_tensor(head_path, hdr, base, EXPERTS + proj)
        for e in range(t.shape[0]):
            if proj == "gate_up_proj":
                half = t.shape[1] // 2
                yield f"{EXPERTS}{e}.gate_proj", t[e, :half]
                yield f"{EXPERTS}{e}.up_proj", t[e, half:]
            else:
                yield f"{EXPERTS}{e}.down_proj", t[e]
        del t


def packed_entries(head_path, observer="clip-mse"):
    """Yield (tensor name, tensor) for every INT4 tensor of the head's experts."""
    import torch

    for prefix, w in expert_matrices(head_path):
        q, scale = quantize(w, observer)
        yield prefix + ".weight_packed", pack(q)
        yield prefix + ".weight_scale", scale
        yield prefix + ".weight_shape", torch.tensor(list(w.shape), dtype=torch.int64)


def mtp_files(ckpt):
    out = {}
    for p in sorted(Path(ckpt).glob("*.safetensors")):
        hdr, _, _, _ = read_header(p)
        keys = [k for k in hdr if k.startswith("mtp.")]
        if keys:
            out[p.name] = keys
    return out


# ----------------------------------------------------------------------------- validate

def rel_rms(a, b):
    a, b = a.float(), b.float()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-30)).item()


def cmd_validate(a):
    import torch

    torch.set_num_threads(4)
    files = mtp_files(a.ckpt)
    where = {k: f for f, ks in files.items() for k in ks}
    print("files with mtp.* tensors:", {f: len(ks) for f, ks in files.items()})
    hdrs = {f: read_header(Path(a.ckpt) / f) for f in files}
    get = lambda k: load_tensor(Path(a.ckpt) / where[k], hdrs[where[k]][0], hdrs[where[k]][2], k)
    ok = True

    # A: dense tensors, first head against the build
    oh, om, ob, _ = read_header(a.old)
    print(f"old head: {len(oh)} tensors, revision {om.get('revision')}")
    dense = sorted(k for k in oh if not k.startswith(EXPERTS))
    nh = nb = None
    if a.new:
        nh, nm, nb, _ = read_header(a.new)
        print(f"new head: {len(nh)} tensors, revision {nm.get('revision')}")
    match = 0
    print("A. dense tensors (old head vs build, bitwise; new vs old relative RMS)")
    for k in dense:
        if k not in where:
            print(f"  MISSING in build: {k}")
            ok = False
            continue
        o, l = load_tensor(a.old, oh, ob, k), get(k)
        same = o.dtype == l.dtype and o.shape == l.shape and tensor_bytes(o) == tensor_bytes(l)
        match += same
        ok &= same
        d = f"{rel_rms(load_tensor(a.new, nh, nb, k), o):.3f}" if nh else "-"
        print(f"  {'==' if same else 'DIFF'} {k} {list(o.shape)} new-vs-old {d}")
    extra = [k for k in where if not k.startswith(EXPERTS) and k not in oh]
    print(f"A: {match} of {len(dense)} dense tensors bitwise equal; build-only dense tensors: {len(extra)}")
    ok &= not extra

    # B: packing of the first head's experts against the build
    for observer in ("clip-mse", "minmax"):
        n = n_scale = n_packed = 0
        worst_nib = worst_scale = 0.0
        nib_diff = nib_total = 0
        for prefix, w in expert_matrices(a.old):
            q, scale = quantize(w, observer)
            ls, lp = get(prefix + ".weight_scale"), get(prefix + ".weight_packed")
            lshape = get(prefix + ".weight_shape").tolist()
            if lshape != list(w.shape):
                raise SystemExit(f"{prefix}: build shape {lshape}, release {list(w.shape)}")
            n += 1
            s_eq = tensor_bytes(scale) == tensor_bytes(ls)
            p_eq = torch.equal(pack(q), lp)
            n_scale += s_eq
            n_packed += p_eq
            if not s_eq:
                worst_scale = max(worst_scale, (scale.float() - ls.float()).abs().max().item())
            if not p_eq:
                d = (unpack(lp, torch.Size(lshape)) != q).sum().item()
                nib_diff += d
                worst_nib = max(worst_nib, d / q.numel())
            nib_total += q.numel()
            if observer == "minmax" and n >= a.minmax_matrices:
                break
        print(f"B [{observer}] {n} matrices: weight_scale exact {n_scale}, weight_packed exact {n_packed}; "
              f"differing 4-bit values {nib_diff} of {nib_total} ({nib_diff / nib_total:.2e}), "
              f"worst matrix {worst_nib:.2e}, max scale difference {worst_scale:.3e}")
        if observer == "clip-mse":
            ok &= n_scale == n and n_packed == n
            if n * 3 != sum(1 for k in where if k.startswith(EXPERTS)):
                print("  build holds expert tensors this scheme does not produce")
                ok = False
    if nh:
        for proj in ("gate_up_proj", "down_proj"):
            k = EXPERTS + proj
            print(f"experts.{proj} new-vs-old relative RMS "
                  f"{rel_rms(load_tensor(a.new, nh, nb, k), load_tensor(a.old, oh, ob, k)):.3f}")
    print("VALIDATION", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- write / verify

def new_payloads(new_head, names):
    """Yield (name, bytes) for the given mtp.* tensor names of a build, from the new head."""
    hdr, _, base, _ = read_header(new_head)
    want = set(names)
    for k in sorted(k for k in hdr if not k.startswith(EXPERTS)):
        if k in want:
            yield k, tensor_bytes(load_tensor(new_head, hdr, base, k))
    if any(k.startswith(EXPERTS) for k in want):
        for k, t in packed_entries(new_head):
            if k in want:
                yield k, tensor_bytes(t)


def same_file(p, q, skip=()):
    """True when p and q hold the same bytes outside the [lo, hi) ranges of skip."""
    if os.path.getsize(p) != os.path.getsize(q):
        return False
    skip = sorted(skip)
    with open(p, "rb") as f, open(q, "rb") as g:
        pos = 0
        for lo, hi in list(skip) + [(os.path.getsize(p), None)]:
            while pos < lo:
                n = min(CHUNK, lo - pos)
                if f.read(n) != g.read(n):
                    return False
                pos += n
            if hi is None:
                break
            f.seek(hi)
            g.seek(hi)
            pos = hi
    return True


def cmd_write(a):
    import shutil
    import torch

    torch.set_num_threads(4)
    src, out = Path(a.ckpt).resolve(), Path(os.path.expanduser(a.out)).resolve()
    if out == src or src in out.parents or out in src.parents:
        raise SystemExit("output must be outside the source checkpoint")
    files = mtp_files(src)
    names = [k for ks in files.values() for k in ks]
    nh, nm, _, _ = read_header(a.new)
    dense = {k for k in nh if not k.startswith(EXPERTS)}
    if {k for k in names if not k.startswith(EXPERTS)} != dense:
        raise SystemExit("dense mtp.* tensor names of the build and of the new head differ")
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        dst = out / p.name
        if p.name in files:
            continue
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and os.readlink(dst) == str(p):
                continue
            raise SystemExit(f"{dst} exists and is not the expected symlink")
        os.symlink(str(p), dst)
    handles, index = {}, {}
    for f in files:
        dst = out / f
        if dst.is_symlink():
            raise SystemExit(f"{dst} is a symlink; refusing to write through it")
        shutil.copyfile(src / f, dst)
        hdr, _, base, _ = read_header(dst)
        handles[f] = open(dst, "r+b")
        for k in files[f]:
            index[k] = (f, base + hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0])
    done = set()
    for k, data in new_payloads(a.new, names):
        f, off, size = index[k]
        if len(data) != size:
            raise SystemExit(f"{k}: {len(data)} bytes for a {size}-byte slot")
        handles[f].seek(off)
        handles[f].write(data)
        done.add(k)
    for h in handles.values():
        h.flush()
        os.fsync(h.fileno())
        h.close()
    if done != set(names):
        raise SystemExit(f"{len(set(names) - done)} mtp.* tensors were not rewritten")
    (out / "MTP_HEAD.json").write_text(json.dumps({
        "source_checkpoint": str(src), "head_repo": nm.get("repo"), "head_revision": nm.get("revision"),
        "rewritten_files": sorted(files), "rewritten_tensors": len(done),
        "packing": "int4 symmetric, group 32, scale = bf16(absmax * r / 7), r in 1.0..0.75 step 0.025, lowest squared error",
    }, indent=1) + "\n")
    print(f"rewrote {len(done)} mtp.* tensors in {len(files)} files under {out}")


def cmd_verify(a):
    import torch

    torch.set_num_threads(4)
    src, out = Path(a.ckpt).resolve(), Path(os.path.expanduser(a.out)).resolve()
    files = mtp_files(src)
    ok = True
    for p in sorted(src.iterdir()):
        dst = out / p.name
        if p.name in files:
            ok &= dst.is_file() and not dst.is_symlink()
        elif not (dst.is_symlink() and os.readlink(dst) == str(p)):
            print(f"  not a symlink to the source: {dst.name}")
            ok = False
    extra = sorted(x.name for x in out.iterdir() if not (src / x.name).exists())
    print(f"symlinks checked; files only in the copy: {extra}")
    expect = {k: hashlib.sha256(d).hexdigest() for k, d in new_payloads(a.new, [k for ks in files.values() for k in ks])}
    changed = 0
    for f, keys in files.items():
        sh, sm, sb, sraw = read_header(src / f)
        dh, dm, db, draw = read_header(out / f)
        head_eq = sraw == draw
        rest_eq = same_file(src / f, out / f, [(sb + sh[k]["data_offsets"][0], sb + sh[k]["data_offsets"][1]) for k in keys])
        good = 0
        for k in keys:
            lo, hi = dh[k]["data_offsets"]
            with open(out / f, "rb") as g:
                g.seek(db + lo)
                new = g.read(hi - lo)
            with open(src / f, "rb") as g:
                g.seek(sb + lo)
                old = g.read(hi - lo)
            good += hashlib.sha256(new).hexdigest() == expect.get(k)
            changed += new != old
        print(f"  {f}: header identical {head_eq}, {len(sh) - len(keys)} non-mtp tensors and padding byte-identical "
              f"{rest_eq}, mtp tensors as expected {good} of {len(keys)}, size {os.path.getsize(out / f)}")
        ok &= head_eq and rest_eq and good == len(keys)
    print(f"mtp.* tensors whose bytes differ from the source: {changed} of {len(expect)}")
    print("VERIFY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="range-fetch the mtp.* tensors of one revision")
    f.add_argument("--repo", default=REPO)
    f.add_argument("--rev", default=NEW_REV)
    f.add_argument("--parent", action="store_true", help="fetch the parent commit of --rev instead")
    f.add_argument("--out", required=True)
    f.add_argument("--token-file", default=os.path.expanduser("~/.secrets/hf_token"))
    f.set_defaults(fn=cmd_fetch)
    v = sub.add_parser("validate", help="first head vs the build: dense bitwise, INT4 packing bitwise")
    v.add_argument("--old", required=True)
    v.add_argument("--new")
    v.add_argument("--ckpt", default=CKPT)
    v.add_argument("--minmax-matrices", type=int, default=768, help="matrices for the min-max comparison")
    v.set_defaults(fn=cmd_validate)
    w = sub.add_parser("write", help="write the swapped copy")
    w.add_argument("--new", required=True)
    w.add_argument("--ckpt", default=CKPT)
    w.add_argument("--out", required=True)
    w.set_defaults(fn=cmd_write)
    c = sub.add_parser("verify", help="re-read a swapped copy against the source and the new head")
    c.add_argument("--new", required=True)
    c.add_argument("--ckpt", default=CKPT)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
