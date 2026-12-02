#!/usr/bin/env python
"""Tile sweep of the two depth-bound attention kernels of a gemma4-31b MTP cycle.

  verify : sglang.kernels.ops.attention.verify_mla  (_verify_mla_prefix_stage1 + combine)
           target verify of 6 rows over a 512-wide global layer, reached through the
           server's own entry point verify_shared_kv_fwd
  decode : sglang.kernels.ops.attention.decode_attention (_fwd_grouped_kernel_stage1 + stage 2)
           one draft row over the same target KV

Tensors are synthetic but have exactly the dtypes / shapes / strides the server passed
(server-capture-rank0.jsonl, written by capture_hook/sitecustomize.py from a live
`scripts/launch.sh gemma4-31b` boot); every run first replays the shipped configuration through
the same recorder and diffs the launch signatures against that capture (`sigcheck` in the JSON).

Timing: the full call (stage 1 + stage 2) is captured into a torch CUDA graph, as the server
runs it, and replayed CALLS times between torch.cuda.synchronize(); REPEATS repeats per
configuration, round-robin over the configurations so drift lands on all of them alike.
Every configuration's output is compared with the shipped configuration's output and with a
float64 torch reference.

One GPU, nothing else running. Writes results JSON; compiles into TRITON_CACHE_DIR.
"""

import argparse
import itertools
import json
import os
import statistics
import subprocess
import time

# The preset's environment (scripts/launch.sh, gemma4-31b block, SPEC_DECODE default) --
# set before the kernel modules are imported, they read it at import.
PRESET_ENV = {
    "SGLANG_VERIFY_SHARED_KV_CUDA": "1",
    "SGLANG_VERIFY_SHARED_KV_TILE": "8,64,8",
    "SGLANG_VERIFY_SHARED_KV_MAX_SPLITS": "40",
    "SGLANG_TRITON_DECODE_GROUPED_BLOCK_N": "64",
    "SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS": "8",
}
os.environ.update(PRESET_ENV)
os.environ.pop("SGLANG_VERIFY_SHARED_KV_STAGES", None)

import torch  # noqa: E402
import triton  # noqa: E402
from triton.runtime import jit as tjit  # noqa: E402
from triton.runtime.errors import OutOfResources  # noqa: E402

import sglang.kernels.ops.attention.decode_attention as dm  # noqa: E402
import sglang.kernels.ops.attention.verify_mla as vm  # noqa: E402

DEV = "cuda:0"
BF16 = torch.bfloat16
E5M2 = torch.float8_e5m2

# ---- captured geometry (server-capture-rank0.jsonl) ---------------------------------------
G = dict(pool=284573, h_q=16, h_kv=2, d=512, q_row_heads=20, verify_idx_len=1572864,
         decode_idx_len=262144)
SWA = dict(pool=14229, h_q=16, h_kv=8, d=256, q_row_heads=32, window=1023,
           verify_idx_len=6138, decode_idx_len=1023)
L_ROWS = 6  # verified rows (--speculative-num-draft-tokens 6)
SHIPPED_VERIFY = dict(block_h=8, block_n=64, warps=8, stages=1, max_splits=40)
SHIPPED_DECODE = dict(block_n=64, warps=8, stages=2, splits=64, block_h=16)


def e5m2_pool(pool, h_kv, d, gen):
    """uint8 storage viewed as float8_e5m2, as MHATokenToKVPool.get_key_buffer returns it."""
    buf = torch.empty((pool, h_kv, d), dtype=torch.uint8, device=DEV)
    step = 32768
    for s in range(0, pool, step):
        n = min(step, pool - s)
        x = torch.randn((n, h_kv, d), generator=gen, device=DEV)
        buf[s : s + n] = x.to(E5M2).view(torch.uint8)
    return buf.view(E5M2)


class Shape:
    """Synthetic tensors for one layer shape (global or sliding-window)."""

    def __init__(self, geo, seed, sliding=False):
        gen = torch.Generator(device=DEV).manual_seed(seed)
        self.geo = geo
        self.sliding = sliding
        d, h_q, h_kv = geo["d"], geo["h_q"], geo["h_kv"]
        self.K = e5m2_pool(geo["pool"], h_kv, d, gen)
        self.V = e5m2_pool(geo["pool"], h_kv, d, gen)
        # logit std ~= 0.1 * sqrt(d): a softmax that is neither flat nor one-hot
        qs = 0.1
        # verify q: a [rows, 16, d] view of the fused q|k|v projection row (stride = row heads * d)
        self.qkv = (torch.randn((L_ROWS, geo["q_row_heads"], d), generator=gen, device=DEV) * qs).to(BF16)
        self.q_ver = self.qkv[:, :h_q, :]
        self.k_ext = torch.randn((L_ROWS, h_kv, d), generator=gen, device=DEV).to(BF16)
        self.v_ext = torch.randn((L_ROWS, h_kv, d), generator=gen, device=DEV).to(BF16)
        self.o_ver = torch.zeros((L_ROWS, h_q, d), dtype=BF16, device=DEV)
        self.qo_indptr = torch.tensor([0, L_ROWS], dtype=torch.int64, device=DEV)
        self.kv_indptr_ver = torch.zeros(2, dtype=torch.int32, device=DEV)
        self.kv_indices_ver = torch.zeros(geo["verify_idx_len"], dtype=torch.int64, device=DEV)
        # decode q: contiguous [1, 16, d]
        self.q_dec = (torch.randn((1, h_q, d), generator=gen, device=DEV) * qs).to(BF16)
        self.o_dec = torch.zeros((1, h_q, d), dtype=BF16, device=DEV)
        self.kv_indptr_dec = torch.zeros(2, dtype=torch.int32, device=DEV)
        self.kv_indices_dec = torch.zeros(geo["decode_idx_len"], dtype=torch.int64, device=DEV)
        self.uneven = torch.zeros(1, dtype=torch.int32, device=DEV)
        self.n = 0
        self.slots = None

    def set_prefix(self, n, shuffled=False, seed=0):
        """Slot table as served: slots 1..n in order (server dump: frac(step == +1) = 1.0)."""
        if shuffled:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            slots = (torch.randperm(self.geo["pool"] - 1, generator=gen)[:n] + 1).to(DEV)
        else:
            slots = torch.arange(1, n + 1, device=DEV, dtype=torch.int64)
        self.n = n
        self.slots = slots
        for indptr, idx in ((self.kv_indptr_ver, self.kv_indices_ver), (self.kv_indptr_dec, self.kv_indices_dec)):
            indptr[0] = 0
            indptr[1] = n
            idx.zero_()
            idx[:n] = slots


# ---- verify -------------------------------------------------------------------------------
def verify_configure(cfg):
    vm._ENV_TILE = (cfg["block_h"], cfg["block_n"], cfg["warps"])
    vm.MAX_N_SPLITS = cfg["max_splits"]
    vm._STAGE1_NUM_STAGES = cfg["stages"]
    vm._VMLA_CACHE.clear()
    vm._ENV_TILE_OVERFLOW.clear()


def verify_call(T):
    """The server's call (triton_backend.forward_extend, target-verify branch)."""
    sw = T.geo["window"] if T.sliding else -1
    ok = vm.verify_shared_kv_fwd(
        T.q_ver, T.k_ext.contiguous(), T.v_ext.contiguous(), T.o_ver,
        T.K, T.V, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver,
        None, True, None, L_ROWS, 1.0, 1.0, 1,
        logit_cap=0.0, sliding_window_size=sw, sinks=None, window_kv_offsets=None,
        xai_temperature_len=-1, max_bs=1,
    )
    assert ok, "verify_shared_kv_fwd declined the shape"


def verify_prepare(T, cfg):
    """Configure + compile + run once. Raises OutOfResources when the tile does not fit shared memory.

    This is verify_shared_kv_fwd's inner `_launch` (the same _get_vmla + call), without its fallback to the
    table tile -- in the server an overflowing env tile silently becomes (4, 64, 8) for the process."""
    verify_configure(cfg)
    g = T.geo
    vk = vm._get_vmla(1, g["h_q"], g["d"], g["d"], L_ROWS, T.q_ver.device, g["h_q"] // g["h_kv"])
    vk(T.q_ver, T.k_ext, T.v_ext, T.K, T.V, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver, 1,
       o_out=T.o_ver, k_scale=1.0, v_scale=1.0, is_causal=True, sinks=None,
       sliding_window_size=(g["window"] if T.sliding else 0))
    torch.cuda.synchronize()
    return dict(block_h=vk.block_h, n_head_blocks=vk.n_head_blocks, num_splits=vk._num_splits(1),
                rows_per_tile=vk.block_h * vk.l_pad,
                active_splits=max(1, min(vk._num_splits(1), T.n // vk.block_n)))


def verify_ref(T):
    """float64 reference: joint softmax over the prefix and the causal draft rows."""
    d, h_kv, h_q = T.geo["d"], T.geo["h_kv"], T.geo["h_q"]
    g = h_q // h_kv
    out = torch.zeros((L_ROWS, h_q, d), dtype=torch.float64, device=DEV)
    causal = torch.tril(torch.ones((L_ROWS, L_ROWS), dtype=torch.bool, device=DEV))
    for h in range(h_kv):
        Kh = T.K[T.slots, h].to(torch.float32).to(torch.float64)
        Vh = T.V[T.slots, h].to(torch.float32).to(torch.float64)
        q = T.q_ver[:, h * g : (h + 1) * g].to(torch.float64)  # [L, g, d]
        lp = torch.einsum("lhd,nd->lhn", q, Kh)
        if T.sliding:
            # row l sits at position n + l; key t visible iff n + l <= t + window
            t = torch.arange(T.n, device=DEV)
            vis = (T.n + torch.arange(L_ROWS, device=DEV))[:, None] <= (t[None, :] + T.geo["window"])
            lp = lp.masked_fill(~vis[:, None, :], float("-inf"))
        ke = T.k_ext[:, h].to(torch.float64)
        ve = T.v_ext[:, h].to(torch.float64)
        le = torch.einsum("lhd,jd->lhj", q, ke).masked_fill(~causal[:, None, :], float("-inf"))
        p = torch.softmax(torch.cat([lp, le], dim=-1), dim=-1)
        out[:, h * g : (h + 1) * g] = p[..., : T.n] @ Vh + p[..., T.n :] @ ve
        del Kh, Vh, lp, p
    return out


# ---- decode -------------------------------------------------------------------------------
class DecodeBufs:
    def __init__(self, T, splits):
        d, h_q = T.geo["d"], T.geo["h_q"]
        self.splits = splits
        self.att_out = torch.zeros((1, h_q, splits, d), dtype=torch.float32, device=DEV)
        self.att_lse = torch.zeros((1, h_q, splits), dtype=torch.float32, device=DEV)
        self.num_kv_splits = torch.full((1,), splits, dtype=torch.int32, device=DEV)


def decode_call_server(T, bufs):
    """The server's call (triton_backend.forward_decode) -- shipped geometry only."""
    dm.decode_attention_fwd(
        T.q_dec, T.K, T.V, T.o_dec, T.kv_indptr_dec, T.kv_indices_dec,
        bufs.att_out, bufs.att_lse, bufs.num_kv_splits, bufs.splits,
        1, 1.0, 1.0,
        logit_cap=0.0, sinks=None, xai_temperature_len=-1, has_mla=False, use_pdl=False,
        page_size=1, score_mod=None, aux_tensors=None, enable_lean=False,
        lean_Mp=None, lean_Lp=None, lean_Op=None, lean_locks=None, uneven_batch=T.uneven,
    )


def decode_stage1_direct(T, bufs, cfg):
    """_decode_grouped_att_m_fwd's launch with the tile spelled out (its num_stages and
    BLOCK_H are literals in the server, so a sweep has to launch the kernel itself)."""
    q, K, V = T.q_dec, T.K, T.V
    d, h_q, h_kv = T.geo["d"], T.geo["h_q"], T.geo["h_kv"]
    g = h_q // h_kv
    head_tiles = triton.cdiv(h_q, min(cfg["block_h"], g))
    ks, kh, kp, kt = dm._extract_kv_strides(K, 1)
    vs, vh, vp, vt = dm._extract_kv_strides(V, 1)
    dm._fwd_grouped_kernel_stage1[(1, head_tiles, bufs.splits)](
        q, K, V, 1.0, T.kv_indptr_dec, T.kv_indices_dec, bufs.att_out, bufs.att_lse, bufs.num_kv_splits,
        q.stride(0), q.stride(1), ks, kh, vs, vh, kp, kt, vp, vt,
        bufs.att_out.stride(0), bufs.att_out.stride(1), bufs.att_out.stride(2),
        kv_group_num=g, q_head_num=h_q, BLOCK_DMODEL=d, BLOCK_DPE=0, BLOCK_DV=d,
        BLOCK_N=cfg["block_n"], BLOCK_H=cfg["block_h"], MIN_BLOCK_KV=dm._MIN_BLOCK_KV,
        logit_cap=0.0, xai_temperature_len=-1,
        num_warps=cfg["warps"], num_stages=cfg["stages"],
        Lk=d, Lv=d, HAS_MLA=False, USE_PDL=False, IS_GFX1250=dm._is_gfx1250 or dm._FP32_SOFTMAX_PV,
        PAGE_SIZE=1, SCORE_MOD=None, Aux0=None, aux0_stride_t=0, aux0_stride_h=0, aux0_len=0,
        forced_kv_splits=0, USE_FORCED=False, uneven_batch=T.uneven, ROTATE_BATCH=False,
    )


def decode_call_direct(T, bufs, cfg):
    decode_stage1_direct(T, bufs, cfg)
    dm._decode_softmax_reducev_fwd(bufs.att_out, bufs.att_lse, T.q_dec, T.o_dec, 1.0, T.V,
                                   T.kv_indptr_dec, bufs.num_kv_splits, bufs.splits, None,
                                   use_pdl=False, forced_kv_splits=0)


def decode_ref(T):
    d, h_kv, h_q = T.geo["d"], T.geo["h_kv"], T.geo["h_q"]
    g = h_q // h_kv
    out = torch.zeros((1, h_q, d), dtype=torch.float64, device=DEV)
    for h in range(h_kv):
        Kh = T.K[T.slots, h].to(torch.float32).to(torch.float64)
        Vh = T.V[T.slots, h].to(torch.float32).to(torch.float64)
        q = T.q_dec[0, h * g : (h + 1) * g].to(torch.float64)
        p = torch.softmax(q @ Kh.T, dim=-1)
        out[0, h * g : (h + 1) * g] = p @ Vh
        del Kh, Vh, p
    return out


# ---- timing -------------------------------------------------------------------------------
def make_graph(fn, per_graph):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(per_graph):
            fn()
    torch.cuda.synchronize()
    return g


def time_graph(g, calls, per_graph):
    n = max(1, calls // per_graph)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / (n * per_graph) * 1e6


def summarize(xs):
    return dict(median_us=round(statistics.median(xs), 2), min_us=round(min(xs), 2), max_us=round(max(xs), 2),
                spread_pct=round(100 * (max(xs) - min(xs)) / statistics.median(xs), 2), n=len(xs))


def errs(o, ref_o, ship_o):
    o64 = o.to(torch.float64)
    out = dict(
        max_abs_vs_ref=float((o64 - ref_o).abs().max()),
        rel_l2_vs_ref=float((o64 - ref_o).norm() / ref_o.norm()),
        finite=bool(torch.isfinite(o64).all()),
    )
    if ship_o is not None:
        s64 = ship_o.to(torch.float64)
        out["max_abs_vs_shipped"] = float((o64 - s64).abs().max())
        out["rel_l2_vs_shipped"] = float((o64 - s64).norm() / s64.norm())
    return out


def gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,fan.speed,utilization.gpu",
             "--format=csv,noheader"], text=True).strip()
    except Exception as e:  # pragma: no cover
        out = repr(e)
    return out


def key_of(cfg):
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def run_set(kind, T, cfgs, calls, repeats, per_graph, ref_o, ship_o, log, stage1_too=False):
    """Compile every configuration, check its output, then time them round-robin."""
    live = []
    rows = []
    for cfg in cfgs:
        row = dict(kind=kind, n_keys=T.n, cfg=dict(cfg))
        try:
            if kind == "verify":
                info = verify_prepare(T, cfg)
                row.update(info)
                o = T.o_ver.clone()
                # the VerifyMLA object (kernel geometry + scratch) must outlive the graph
                vk = next(iter(vm._VMLA_CACHE.values()))
                tile = vm._ENV_TILE
                stages = vm._STAGE1_NUM_STAGES
                msplits = vm.MAX_N_SPLITS

                def fn(T=T, vk=vk, tile=tile, stages=stages, msplits=msplits):
                    # same launch as verify_shared_kv_fwd._launch, on the object it built for this tile
                    vm._ENV_TILE, vm._STAGE1_NUM_STAGES, vm.MAX_N_SPLITS = tile, stages, msplits
                    vk(T.q_ver, T.k_ext, T.v_ext, T.K, T.V, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver, 1,
                       o_out=T.o_ver, k_scale=1.0, v_scale=1.0, is_causal=True, sinks=None,
                       sliding_window_size=(T.geo["window"] if T.sliding else 0))

                def fn1(T=T, vk=vk, stages=stages, msplits=msplits):
                    vm._STAGE1_NUM_STAGES, vm.MAX_N_SPLITS = stages, msplits
                    vk._run_prefix_kernel(1, vk._num_splits(1), T.q_ver, T.K, T.V, T.qo_indptr, T.kv_indptr_ver,
                                          T.kv_indices_ver, 1, 1.0, 1.0,
                                          sliding_window_size=(T.geo["window"] if T.sliding else 0))
            else:
                bufs = DecodeBufs(T, cfg["splits"])
                decode_call_direct(T, bufs, cfg)
                torch.cuda.synchronize()
                o = T.o_dec.clone()
                g_ = T.geo["h_q"] // T.geo["h_kv"]
                row.update(head_tiles=triton.cdiv(T.geo["h_q"], min(cfg["block_h"], g_)), num_splits=cfg["splits"])

                def fn(T=T, bufs=bufs, cfg=cfg):
                    decode_call_direct(T, bufs, cfg)

                def fn1(T=T, bufs=bufs, cfg=cfg):
                    decode_stage1_direct(T, bufs, cfg)
            row["check"] = errs(o, ref_o, ship_o)
            g = make_graph(fn, per_graph)
            g1 = make_graph(fn1, per_graph) if stage1_too else None
            # A CUDA graph holds raw pointers: the closures (and through them the scratch buffers and
            # the split-count tensor) must stay alive for as long as the graph is replayed.
            live.append(dict(row=row, g=g, g1=g1, keep=(fn, fn1), eager_out=o,
                             out=(T.o_ver if kind == "verify" else T.o_dec)))
        except OutOfResources as e:
            row["error"] = "OutOfResources: " + str(e)[:120]
        except Exception as e:  # compile failures of out-of-range tiles are data, not crashes
            row["error"] = type(e).__name__ + ": " + str(e).replace("\n", " ")[:200]
        rows.append(row)
        log(f"  prepared {kind} {key_of(cfg)} -> {row.get('error', 'ok')}")
    # the graph must reproduce the eager output bit for bit (same kernels, same inputs) -- this is what
    # catches a graph that replays against freed buffers or skips its stage 1
    for e in live:
        e["out"].zero_()
        e["g"].replay()
        torch.cuda.synchronize()
        e["row"]["graph_replay_equals_eager"] = bool(torch.equal(e["out"], e["eager_out"]))
    # pilot: configurations far off the pace get a quarter of the calls (never below 50)
    for e in live:
        e["pilot"] = time_graph(e["g"], max(10, 20 // per_graph * per_graph), per_graph)
    fastest = min((e["pilot"] for e in live), default=0.0)
    for e in live:
        e["calls"] = calls if e["pilot"] <= 1.5 * fastest else max(50, calls // 4)
        e["s"], e["s1"] = [], []
    for rep in range(repeats):
        order = live if rep % 2 == 0 else live[::-1]
        for e in order:
            e["s"].append(time_graph(e["g"], e["calls"], per_graph))
            if e["g1"] is not None:
                e["s1"].append(time_graph(e["g1"], e["calls"], per_graph))
    for e in live:
        r = e["row"]
        r["calls_per_repeat"] = e["calls"]
        r["full_call"] = summarize(e["s"])
        if e["g1"] is not None:
            r["stage1_only"] = summarize(e["s1"])
    del live
    torch.cuda.empty_cache()
    return rows


# ---- signature check ----------------------------------------------------------------------
def _desc(x):
    if torch.is_tensor(x):
        return {"tensor": True, "dtype": str(x.dtype), "shape": list(x.shape), "strides": list(x.stride()),
                "contiguous": bool(x.is_contiguous()), "device": str(x.device)}
    if isinstance(x, (int, float, bool, str)) or x is None:
        return x
    return repr(x)[:120]


class Recorder:
    def __init__(self):
        self.records = []
        self._orig = None

    def __enter__(self):
        rec = self
        self._orig = tjit.JITFunction.run

        def run(self, *args, grid, warmup, **kwargs):
            names = list(getattr(self, "arg_names", []))
            rec.records.append({
                "kernel": getattr(self, "__name__", None) or self.fn.__name__,
                "grid": list(grid),
                "args": {names[i] if i < len(names) else f"arg{i}": _desc(a) for i, a in enumerate(args)},
                "kwargs": {k: _desc(v) for k, v in kwargs.items()},
            })
            return rec._orig(self, *args, grid=grid, warmup=warmup, **kwargs)

        tjit.JITFunction.run = run
        return self

    def __exit__(self, *a):
        tjit.JITFunction.run = self._orig


def sigcheck(Tg, Ts, capture_path, log):
    """Launch signatures of this bench (shipped config) vs the server's captured ones."""
    server = {}
    for line in open(capture_path):
        r = json.loads(line)
        if r.get("capturing") and "kernel" in r:
            server.setdefault(r["kernel"], []).append({k: r[k] for k in ("kernel", "grid", "args", "kwargs")})
    out = []

    def compare(label, recs):
        for rec in recs:
            cands = server.get(rec["kernel"], [])
            # round-trip through JSON so tuples / floats compare as the capture file stores them
            rec = json.loads(json.dumps(rec, default=str))
            match = any(rec == c for c in cands)
            diff = None
            if not match and cands:
                best = min(cands, key=lambda c: sum(1 for k in ("grid",) if c[k] != rec[k])
                           + sum(1 for k in set(c["args"]) | set(rec["args"]) if c["args"].get(k) != rec["args"].get(k))
                           + sum(1 for k in set(c["kwargs"]) | set(rec["kwargs"]) if c["kwargs"].get(k) != rec["kwargs"].get(k)))
                diff = {"grid": [rec["grid"], best["grid"]] if rec["grid"] != best["grid"] else None}
                for sect in ("args", "kwargs"):
                    for k in sorted(set(best[sect]) | set(rec[sect])):
                        if best[sect].get(k) != rec[sect].get(k):
                            diff[f"{sect}.{k}"] = {"bench": rec[sect].get(k), "server": best[sect].get(k)}
            out.append(dict(path=label, kernel=rec["kernel"], grid=rec["grid"], identical_to_server=match, diff=diff))
            log(f"  sigcheck {label:34s} {rec['kernel']:28s} grid={rec['grid']} identical={match}")
            if diff:
                log("    diff: " + json.dumps(diff)[:600])

    for T, tag in ((Tg, "global"), (Ts, "sliding")):
        verify_configure(SHIPPED_VERIFY)
        with Recorder() as r:
            verify_call(T)
        compare(f"verify/{tag}/server-entry", r.records)
        bufs = DecodeBufs(T, SHIPPED_DECODE["splits"])
        with Recorder() as r:
            decode_call_server(T, bufs)
        compare(f"decode/{tag}/server-entry", r.records)
        with Recorder() as r:
            decode_call_direct(T, bufs, SHIPPED_DECODE)
        compare(f"decode/{tag}/bench-direct-launch", r.records)
    torch.cuda.synchronize()
    return out


# ---- sweeps -------------------------------------------------------------------------------
def top(rows, k):
    """Fastest k distinct configurations whose output is sane (finite, within 5 % rel-L2 of float64)."""
    ok = [r for r in rows if "full_call" in r and r["check"]["finite"] and r["check"]["rel_l2_vs_ref"] < 0.05
          and r.get("graph_replay_equals_eager")]
    out, seen = [], set()
    for r in sorted(ok, key=lambda r: r["full_call"]["median_us"]):
        key = key_of(r["cfg"])
        if key not in seen:
            seen.add(key)
            out.append(r)
        if len(out) == k:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--capture", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "server-capture-rank0.jsonl"))
    ap.add_argument("--depths", type=int, nargs="+", default=[240763, 32731],
                    help="prefix keys; 240763 is what the '250K' natural-prompt bench point serves, 32731 the '32K' one")
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="tiny grid, for a smoke run")
    ap.add_argument("--only", choices=["verify", "decode"], default=None)
    ap.add_argument("--fine", action="store_true",
                    help="second pass: split counts around one-program-per-SM on the shipped tiles and the best "
                         "decode tiles, 2x calls and 2x repeats, plus the sliding-window shape")
    args = ap.parse_args()

    t_start = time.time()

    def log(msg):
        print(f"[{time.time() - t_start:7.1f}s] {msg}", flush=True)

    res = dict(
        meta=dict(
            date=time.strftime("%Y-%m-%d %H:%M:%S"), gpu=torch.cuda.get_device_name(0),
            sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
            torch=torch.__version__, triton=triton.__version__, sglang_tree=os.path.dirname(os.path.dirname(vm.__file__)),
            preset_env=PRESET_ENV, calls=args.calls, repeats=args.repeats, depths=args.depths,
            geometry_global=G, geometry_sliding=SWA, rows=L_ROWS,
            shipped_verify=SHIPPED_VERIFY, shipped_decode=SHIPPED_DECODE,
            upcast_k=bool(vm._UPCAST_K), gpu_state_start=gpu_state(),
            timing="torch CUDA graph of the full call (stage 1 + stage 2) replayed `calls` times between synchronizes; "
                   "`repeats` repeats round-robin; us per call",
        ),
        sigcheck=None, verify={}, decode={}, sliding={}, shuffled={},
    )

    def save():
        res["meta"]["gpu_state_end"] = gpu_state()
        res["meta"]["elapsed_s"] = round(time.time() - t_start, 1)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)

    assert vm._ENV_TILE == (8, 64, 8) and vm.MAX_N_SPLITS == 40 and vm._STAGE1_NUM_STAGES == 1, "preset env not in force"
    assert dm._GROUPED_BLOCK_N == 64 and dm._GROUPED_NUM_WARPS == 8

    Tg = Shape(G, seed=1)
    Ts = Shape(SWA, seed=2, sliding=True)
    Tg.set_prefix(args.depths[0])
    Ts.set_prefix(SWA["window"])
    log("tensors built")

    res["sigcheck"] = sigcheck(Tg, Ts, args.capture, log)
    save()

    if args.fine:
        v_fine = [dict(SHIPPED_VERIFY, max_splits=sp) for sp in (32, 36, 38, 39, 40, 41, 42, 43, 44, 48, 80, 82)]
        d_tiles_fine = [dict(block_n=64, warps=8, stages=2, block_h=16),  # shipped tile (env + flag reach it)
                        dict(block_n=32, warps=4, stages=3, block_h=16),
                        dict(block_n=32, warps=4, stages=1, block_h=16),
                        dict(block_n=64, warps=4, stages=1, block_h=16),
                        dict(block_n=64, warps=8, stages=2, block_h=8)]
        d_fine = [dict(t, splits=sp) for t in d_tiles_fine for sp in (32, 36, 38, 40, 41, 42, 44, 64, 80, 82)]
        res["fine"] = dict(verify={}, decode={})
        for depth in args.depths:
            Tg.set_prefix(depth)
            per_graph = 1 if depth > 100000 else 4
            calls = (args.calls if depth > 100000 else args.calls * 4) * 2
            log(f"=== fine verify, {depth} keys ===")
            ref = verify_ref(Tg)
            verify_configure(SHIPPED_VERIFY)
            verify_call(Tg)
            torch.cuda.synchronize()
            ship_o = Tg.o_ver.clone()
            res["fine"]["verify"][str(depth)] = run_set("verify", Tg, v_fine, calls, args.repeats * 2, per_graph, ref,
                                                        ship_o, log, stage1_too=True)
            save()
            log(f"=== fine decode, {depth} keys ===")
            ref = decode_ref(Tg)
            bufs = DecodeBufs(Tg, SHIPPED_DECODE["splits"])
            decode_call_server(Tg, bufs)
            torch.cuda.synchronize()
            ship_o = Tg.o_dec.clone()
            res["fine"]["decode"][str(depth)] = run_set("decode", Tg, d_fine, calls, args.repeats * 2, per_graph, ref,
                                                        ship_o, log, stage1_too=True)
            save()
        log("=== fine, sliding-window shape ===")
        ref = verify_ref(Ts)
        verify_configure(SHIPPED_VERIFY)
        verify_call(Ts)
        torch.cuda.synchronize()
        ship_o = Ts.o_ver.clone()
        res["fine"]["sliding_verify"] = run_set("verify", Ts, v_fine, args.calls * 10, args.repeats * 2, 20, ref, ship_o,
                                                log, stage1_too=True)
        ref = decode_ref(Ts)
        bufs = DecodeBufs(Ts, SHIPPED_DECODE["splits"])
        decode_call_server(Ts, bufs)
        torch.cuda.synchronize()
        ship_o = Ts.o_dec.clone()
        res["fine"]["sliding_decode"] = run_set("decode", Ts, d_fine, args.calls * 10, args.repeats * 2, 20, ref, ship_o,
                                                log, stage1_too=True)
        save()
        log("done")
        return

    # ---------------- verify grid ----------------
    if args.quick:
        v_tiles = [dict(block_h=8, block_n=bn, warps=w, stages=1) for bn in (32, 64) for w in (4, 8)]
        v_splits = [32, 40, 64]
        d_tiles = [dict(block_n=bn, warps=w, stages=2, block_h=16) for bn in (32, 64) for w in (4, 8)]
        d_splits = [48, 64, 96]
        n_top = 2
    else:
        # 512-wide heads: a 64-row tile (block_h 8) fits shared memory at 16 keys for any pipeline depth, at
        # 32 / 64 keys only at num_stages 1, and not at all from 128 keys (probed; the 256-key compiles alone
        # take minutes each). The 32-row tile (block_h 4) is swept in full.
        v_tiles = [dict(block_h=8, block_n=16, warps=w, stages=st) for w in (2, 4, 8, 16) for st in (1, 2, 3)]
        v_tiles += [dict(block_h=8, block_n=bn, warps=w, stages=1) for bn in (32, 64) for w in (2, 4, 8, 16)]
        v_tiles += [dict(block_h=8, block_n=bn, warps=8, stages=2) for bn in (32, 64)]
        v_tiles += [dict(block_h=8, block_n=128, warps=w, stages=1) for w in (8, 16)]
        v_tiles += [dict(block_h=4, block_n=bn, warps=w, stages=st)
                    for bn, w, st in itertools.product((16, 32, 64, 128), (2, 4, 8, 16), (1, 2, 3))]
        v_tiles += [dict(block_h=4, block_n=256, warps=8, stages=1)]
        v_tiles += [dict(block_h=2, block_n=bn, warps=w, stages=1) for bn in (64, 128) for w in (4, 8)]
        v_splits = [16, 20, 24, 32, 40, 41, 48, 56, 64, 80, 96, 128, 160, 256]
        d_tiles = [dict(block_n=bn, warps=w, stages=st, block_h=16)
                   for bn, w, st in itertools.product((16, 32, 64, 128), (2, 4, 8, 16), (1, 2, 3, 4))]
        d_tiles += [dict(block_n=64, warps=8, stages=2, block_h=bh) for bh in (8, 32)]
        d_splits = [16, 24, 32, 40, 48, 64, 80, 82, 96, 128, 160, 256]
        n_top = 6

    for depth in args.depths:
        Tg.set_prefix(depth)
        per_graph = 1 if depth > 100000 else 4
        calls = args.calls if depth > 100000 else args.calls * 4  # a shallow call is ~6x shorter
        dkey = str(depth)

        if args.only in (None, "verify"):
            log(f"=== verify, {depth} keys ===")
            ref = verify_ref(Tg)
            verify_configure(SHIPPED_VERIFY)
            verify_call(Tg)
            torch.cuda.synchronize()
            ship_o = Tg.o_ver.clone()
            # phase 1: tile at the shipped split bound
            tiles = [dict(t, max_splits=SHIPPED_VERIFY["max_splits"]) for t in v_tiles]
            rows = run_set("verify", Tg, tiles, calls, args.repeats, per_graph, ref, ship_o, log)
            res["verify"][dkey] = dict(tile_sweep=rows)
            save()
            # phase 2: split bound on the best tiles (+ shipped tile)
            best = [r["cfg"] for r in top(rows, n_top)]
            ship_tile = {k: SHIPPED_VERIFY[k] for k in ("block_h", "block_n", "warps", "stages")}
            tiles2 = []
            for c in best + [dict(ship_tile, max_splits=40)]:
                t = {k: c[k] for k in ("block_h", "block_n", "warps", "stages")}
                if t not in tiles2:
                    tiles2.append(t)
            cfgs2 = [dict(t, max_splits=s) for t in tiles2 for s in v_splits]
            rows2 = run_set("verify", Tg, cfgs2, calls, args.repeats, per_graph, ref, ship_o, log)
            res["verify"][dkey]["split_sweep"] = rows2
            save()
            # phase 3: finalists vs shipped, more repeats, stage 1 alone as well
            fin = [r["cfg"] for r in top(rows + rows2, 5)]
            if SHIPPED_VERIFY not in fin:
                fin.append(dict(SHIPPED_VERIFY))
            rows3 = run_set("verify", Tg, fin, calls * 2, args.repeats * 2, per_graph, ref, ship_o, log, stage1_too=True)
            res["verify"][dkey]["finalists"] = rows3
            save()
            del ref

        if args.only in (None, "decode"):
            log(f"=== decode, {depth} keys ===")
            ref = decode_ref(Tg)
            bufs = DecodeBufs(Tg, SHIPPED_DECODE["splits"])
            decode_call_server(Tg, bufs)
            torch.cuda.synchronize()
            ship_o = Tg.o_dec.clone()
            tiles = [dict(t, splits=SHIPPED_DECODE["splits"]) for t in d_tiles]
            rows = run_set("decode", Tg, tiles, calls, args.repeats, per_graph, ref, ship_o, log)
            res["decode"][dkey] = dict(tile_sweep=rows)
            save()
            best = [r["cfg"] for r in top(rows, n_top)]
            ship_tile = {k: SHIPPED_DECODE[k] for k in ("block_n", "warps", "stages", "block_h")}
            tiles2 = []
            for c in best + [dict(ship_tile)]:
                t = {k: c[k] for k in ("block_n", "warps", "stages", "block_h")}
                if t not in tiles2:
                    tiles2.append(t)
            cfgs2 = [dict(t, splits=s) for t in tiles2 for s in d_splits]
            rows2 = run_set("decode", Tg, cfgs2, calls, args.repeats, per_graph, ref, ship_o, log)
            res["decode"][dkey]["split_sweep"] = rows2
            save()
            fin = [r["cfg"] for r in top(rows + rows2, 5)]
            ship_cfg = {k: SHIPPED_DECODE[k] for k in ("block_n", "warps", "stages", "block_h", "splits")}
            if ship_cfg not in fin:
                fin.append(ship_cfg)
            rows3 = run_set("decode", Tg, fin, calls * 2, args.repeats * 2, per_graph, ref, ship_o, log, stage1_too=True)
            res["decode"][dkey]["finalists"] = rows3
            save()
            del ref

    # ---------------- guards on the deep point's finalists ----------------
    deep = str(args.depths[0])
    # (a) the same env tile also governs the sliding-window layers (50 verify + 15 draft visits a cycle)
    Ts.set_prefix(SWA["window"])
    if deep in res["verify"]:
        log("=== sliding-window shape, verify finalists ===")
        ref = verify_ref(Ts)
        verify_configure(SHIPPED_VERIFY)
        verify_call(Ts)
        torch.cuda.synchronize()
        ship_o = Ts.o_ver.clone()
        fin = [r["cfg"] for r in res["verify"][deep]["finalists"]]
        res["sliding"]["verify"] = run_set("verify", Ts, fin, args.calls * 10, args.repeats, 20, ref, ship_o, log)
        save()
    if deep in res["decode"]:
        log("=== sliding-window shape, decode finalists ===")
        ref = decode_ref(Ts)
        bufs = DecodeBufs(Ts, SHIPPED_DECODE["splits"])
        decode_call_server(Ts, bufs)
        torch.cuda.synchronize()
        ship_o = Ts.o_dec.clone()
        fin = [r["cfg"] for r in res["decode"][deep]["finalists"]]
        res["sliding"]["decode"] = run_set("decode", Ts, fin, args.calls * 10, args.repeats, 20, ref, ship_o, log)
        save()
    # (b) a fragmented slot table (the served one was perfectly sequential)
    Tg.set_prefix(args.depths[0], shuffled=True, seed=7)
    if deep in res["verify"]:
        log("=== shuffled slot table, verify finalists ===")
        ref = verify_ref(Tg)
        fin = [r["cfg"] for r in res["verify"][deep]["finalists"]]
        res["shuffled"]["verify"] = run_set("verify", Tg, fin, args.calls, args.repeats, 1, ref, None, log)
        save()
    if deep in res["decode"]:
        log("=== shuffled slot table, decode finalists ===")
        ref = decode_ref(Tg)
        fin = [r["cfg"] for r in res["decode"][deep]["finalists"]]
        res["shuffled"]["decode"] = run_set("decode", Tg, fin, args.calls, args.repeats, 1, ref, None, log)
        save()
    log("done")


if __name__ == "__main__":
    main()
