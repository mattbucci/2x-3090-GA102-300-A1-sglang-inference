#!/usr/bin/env python
"""Phase 1: is there a cheaper softmax.V dot for the gemma4-31b target-verify stage-1 kernel?

Reuses the replay harness of ../gemma4-31b-verify-tile-sweep-2026-12-01/tile_sweep.py (captured shapes,
dtypes, strides, sequential int64 slot table, CUDA-graph replay timing, launch-signature check against the
server capture) and times pv_kernel._pv_stage1, a line-for-line copy of the tree's
`_verify_mla_prefix_stage1` with a PV switch on the P.V dot (see pv_kernel.py for the list).

Per variant: us per call (stage 1 alone and stage 1 + stage 2), the tensor-core instructions the compiled
kernel contains (PTX census), and the output error against the shipped kernel and a float64 reference, on
five input regimes (random / flat / sharp / one planted key at two strengths).  The same float64 reference
with the bf16 V the cache was rounded from gives the error fp8 storage of V already carries.

One GPU, nothing else running.  TRITON_CACHE_DIR on a tmpfs.  The serving tree is only imported.
"""

import argparse
import collections
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gemma4-31b-verify-tile-sweep-2026-12-01"))
sys.path.insert(0, HERE)
import tile_sweep as ts  # noqa: E402  (sets the preset env, imports the tree's kernel modules)

import torch  # noqa: E402
import triton  # noqa: E402
from triton.runtime import jit as tjit  # noqa: E402

import pv_kernel as pk  # noqa: E402

vm = ts.vm
DEV, BF16, E5M2 = ts.DEV, ts.BF16, ts.E5M2
G, L_ROWS = ts.G, ts.L_ROWS
D, H_Q, H_KV = G["d"], G["h_q"], G["h_kv"]
GRP = H_Q // H_KV

SCENARIOS = ["random", "flat", "sharp", "planted12", "planted30"]
SCENARIO_NOTES = {
    "random": "q ~ 0.1 N(0,1): logit std 2.3 (the tile-sweep / V-from-K harness input)",
    "flat": "q ~ 0.001 N(0,1): logit std 0.023, every key carries the same weight",
    "sharp": "q ~ 0.5 N(0,1): logit std 11, a handful of keys per row carry the mass",
    "planted12": "all rows of a KV head share one direction u (+3 % noise); one key = 12 u / |u|^2: logit +12 "
                 "over a std-2.3 bulk, the key holds about half the mass at 240K",
    "planted30": "same, logit +30: the key holds all the mass, the bulk is 1e-13 a key",
}
# (tile) -> PV modes timed on it.  fp32 V (64 keys x 512 x 4 B = 128 KB) cannot sit in shared memory at the
# shipped tile, so the fp32 dots are also built on the 32-key tile next to that tile's own stock kernel.
TILE_PLAN = [
    ((8, 64, 8), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 11, 14]),
    ((8, 32, 8), [0, 2, 3, 6, 13]),
]


# ---- compiled-kernel capture (PTX census) ---------------------------------------------------
class KernelTap:
    """Collects the CompiledKernel objects JITFunction.run returns while active."""

    def __init__(self):
        self.kernels = []

    def __enter__(self):
        tap = self
        self._orig = tjit.JITFunction.run

        def run(self, *args, grid, warmup, **kwargs):
            k = tap._orig(self, *args, grid=grid, warmup=warmup, **kwargs)
            tap.kernels.append((getattr(self, "__name__", None) or self.fn.__name__, k))
            return k

        tjit.JITFunction.run = run
        return self

    def __exit__(self, *a):
        tjit.JITFunction.run = self._orig


def ptx_census(kernel):
    ptx = kernel.asm["ptx"]
    # instruction stream without debug locations / names, for "is this the same machine code as the tree kernel"
    body = "\n".join(l.strip() for l in ptx.split(".section")[0].splitlines()
                     if l.strip() and not l.strip().startswith((".loc", ".file", "//")))
    body = re.sub(r"_pv_stage1|_verify_mla_prefix_stage1", "K", body)
    mma = collections.Counter(re.findall(r"mma\.sync[\w.]*", ptx))
    return dict(
        mma_instructions=dict(mma),
        fma_f32=len(re.findall(r"\bfma\.rn\.f32\b", ptx)),
        mul_f32=len(re.findall(r"\bmul\.(?:rn\.)?f32\b", ptx)),
        ptx_lines=ptx.count("\n"),
        shared_bytes=int(getattr(kernel.metadata, "shared", -1)),
        instructions=body.count("\n") + 1,
        ptx_sha1=__import__("hashlib").sha1(body.encode()).hexdigest(),
    )


# ---- launches -------------------------------------------------------------------------------
def pv_stage1(vk, T, pv):
    """VerifyMLA._run_prefix_kernel's launch, argument for argument, on the copy."""
    num_splits = vk._num_splits(1)
    q, K, V = T.q_ver, T.K, T.V
    return pk._pv_stage1[(1, vk.n_head_blocks, num_splits)](
        q, K, V, 1, 1.0, 1.0, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver,
        vk.att_out, vk.att_lse, num_splits,
        q.stride(0), q.stride(1), K.stride(0), V.stride(0), K.stride(1), V.stride(1),
        vk.att_out.stride(0), vk.att_out.stride(1), vk.att_out.stride(2), vk.att_out.stride(3),
        vk.att_lse.stride(0), vk.att_lse.stride(1), vk.att_lse.stride(2),
        H_Q=vk.h_q, L_EXT=vk.l_pad, BLOCK_H=vk.block_h, KV_GROUP_NUM=vk.kv_group_num,
        HAS_KV_HEADS=vk.has_kv_heads, NOPE_DIM=vk.nope_dim, PE_DIM=vk.pe_dim, V_HEAD_DIM=vk.v_head_dim,
        BLOCK_DNOPE=triton.next_power_of_2(vk.nope_dim), BLOCK_DPE=max(1, triton.next_power_of_2(vk.pe_dim)),
        BLOCK_DV=triton.next_power_of_2(vk.v_head_dim), BLOCK_N=vk.block_n,
        UPCAST_K=vm._UPCAST_K, SLIDING_WINDOW_SIZE=0, PV=pv,
        num_warps=vk.num_warps, num_stages=vm._STAGE1_NUM_STAGES,
    )


def stage2(vk, T):
    vk._run_combine_kernel(1, vk._num_splits(1), T.q_ver, T.k_ext, T.v_ext, T.o_ver, T.qo_indptr,
                           T.kv_indptr_ver, 1, is_causal=True, sinks=None)


def tree_stage1(vk, T):
    vk._run_prefix_kernel(1, vk._num_splits(1), T.q_ver, T.K, T.V, T.qo_indptr, T.kv_indptr_ver,
                          T.kv_indices_ver, 1, 1.0, 1.0, sliding_window_size=0)


def tree_full(vk, T):
    vk(T.q_ver, T.k_ext, T.v_ext, T.K, T.V, T.qo_indptr, T.kv_indptr_ver, T.kv_indices_ver, 1,
       o_out=T.o_ver, k_scale=1.0, v_scale=1.0, is_causal=True, sinks=None, sliding_window_size=0)


def snapshot(vk, T, active):
    """(stage-1 partial outputs [16, active, 6, 512] bf16, lse [16, active, 6], final [6, 16, 512])."""
    torch.cuda.synchronize()
    return (vk.att_out[0, :, :active, :L_ROWS, :].clone(), vk.att_lse[0, :, :active, :L_ROWS].clone(),
            T.o_ver.clone())


# ---- inputs ---------------------------------------------------------------------------------
class Inputs:
    def __init__(self, T, seed):
        self.T = T
        gen = torch.Generator(device=DEV).manual_seed(seed)
        # V as the server builds it: a bf16 value rounded to e5m2 at the cache write
        self.V_true = torch.empty((G["pool"], H_KV, D), dtype=BF16, device=DEV)
        Vu8 = T.V.view(torch.uint8)
        step = 32768
        for s in range(0, G["pool"], step):
            m = min(step, G["pool"] - s)
            v = torch.randn((m, H_KV, D), generator=gen, device=DEV).to(BF16)
            self.V_true[s : s + m] = v
            Vu8[s : s + m] = v.to(E5M2).view(torch.uint8)
        self.noise = torch.randn(T.qkv.shape, generator=gen, device=DEV)
        self.u = torch.randn((H_KV, D), generator=gen, device=DEV) * 0.1
        self._saved = None

    def set(self, name, n):
        T = self.T
        self.restore()
        if name in ("random", "flat", "sharp"):
            T.qkv.copy_((self.noise * {"random": 0.1, "flat": 0.001, "sharp": 0.5}[name]).to(BF16))
            return None
        gain = float(name[len("planted"):])
        q = self.noise * 0.03
        for h in range(H_KV):
            q[:, h * GRP : (h + 1) * GRP, :] += self.u[h]
        T.qkv.copy_(q.to(BF16))
        # the planted key: index n // 3 + 17 of the prefix (inside split 13 of 40, mid-split), both KV heads
        idx = n // 3 + 17
        slot = int(T.slots[idx])
        Ku8 = T.K.view(torch.uint8)
        self._saved = (slot, Ku8[slot].clone())
        for h in range(H_KV):
            k = (self.u[h] * (gain / float(self.u[h].double().pow(2).sum()))).to(BF16)
            Ku8[slot, h] = k.to(E5M2).view(torch.uint8)
        return dict(planted_index=idx, planted_slot=slot)

    def restore(self):
        if self._saved is not None:
            slot, rows = self._saved
            self.T.K.view(torch.uint8)[slot] = rows
            self._saved = None


def refs_fp64(T, V_true, active):
    """float64 references with the stored e5m2 V and with the bf16 V it was rounded from.

    Returns per V source: stage-1 partials [16, active, 6, 512], final [6, 16, 512]; plus the weight
    statistics of the prefix softmax (participation count 1 / sum p^2, largest weight)."""
    n = T.n
    per = n // active
    bounds = [(s * per, n if s == active - 1 else (s + 1) * per) for s in range(active)]
    causal = torch.tril(torch.ones((L_ROWS, L_ROWS), dtype=torch.bool, device=DEV))
    out = {k: dict(stage1=torch.zeros((H_Q, active, L_ROWS, D), dtype=torch.float64, device=DEV),
                   final=torch.zeros((L_ROWS, H_Q, D), dtype=torch.float64, device=DEV)) for k in ("e5m2", "bf16")}
    part, pmax = [], []
    for h in range(H_KV):
        Kh = T.K[T.slots, h].to(torch.float32).to(torch.float64)
        q = T.q_ver[:, h * GRP : (h + 1) * GRP].to(torch.float64)  # [L, g, d]
        lp = torch.einsum("lhd,nd->lhn", q, Kh)
        del Kh
        ke, ve = T.k_ext[:, h].to(torch.float64), T.v_ext[:, h].to(torch.float64)
        le = torch.einsum("lhd,jd->lhj", q, ke).masked_fill(~causal[:, None, :], float("-inf"))
        p = torch.softmax(torch.cat([lp, le], dim=-1), dim=-1)
        pp = torch.softmax(lp, dim=-1)
        part.append((1.0 / pp.pow(2).sum(-1)).flatten())
        pmax.append(pp.max(-1).values.flatten())
        del pp
        for key, Vsrc in (("e5m2", T.V), ("bf16", V_true)):
            Vh = Vsrc[T.slots, h].to(torch.float32).to(torch.float64)
            out[key]["final"][:, h * GRP : (h + 1) * GRP] = p[..., :n] @ Vh + p[..., n:] @ ve
            for s, (a, b) in enumerate(bounds):
                ps = torch.softmax(lp[..., a:b], dim=-1)  # [L, g, keys]
                out[key]["stage1"][h * GRP : (h + 1) * GRP, s] = (ps @ Vh[a:b]).permute(1, 0, 2)
            del Vh
        del lp, p
    part, pmax = torch.cat(part), torch.cat(pmax)
    stats = dict(participation_median=float(part.median()), participation_min=float(part.min()),
                 participation_max=float(part.max()), largest_weight_median=float(pmax.median()),
                 largest_weight_max=float(pmax.max()))
    return out, stats


def err(a, b):
    """a against b: max abs, relative L2 over everything, worst relative L2 of one 512-vector."""
    a, b = a.to(torch.float64), b.to(torch.float64)
    d = a - b
    rows = d.norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-300)
    return dict(max_abs=float(d.abs().max()), rel_l2=float(d.norm() / b.norm()), worst_vec_rel_l2=float(rows.max()),
                median_vec_rel_l2=float(rows.median()))


# ---- main -----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--capture", default=os.path.join(os.path.dirname(os.path.abspath(ts.__file__)), "server-capture-rank0.jsonl"))
    ap.add_argument("--depths", type=int, nargs="+", default=[240763, 32731])
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    assert vm._ENV_TILE == (8, 64, 8) and vm.MAX_N_SPLITS == 40 and vm._STAGE1_NUM_STAGES == 1 and vm._UPCAST_K
    res = dict(meta=dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        triton=triton.__version__, sglang_tree=os.path.dirname(os.path.dirname(vm.__file__)),
        calls=args.calls, repeats=args.repeats, depths=args.depths, upcast_k=bool(vm._UPCAST_K),
        shipped_verify=ts.SHIPPED_VERIFY, pv_names=pk.PV_NAMES, scenarios=SCENARIO_NOTES,
        tile_plan=[[list(t), m] for t, m in TILE_PLAN], gpu_state_start=ts.gpu_state(),
        timing="torch CUDA graph of the call replayed `calls` times between synchronizes (x4 calls, 4 calls per "
               "graph below 100K keys); `repeats` repeats round-robin over the variants; us per call",
    ), sigcheck=None, sigcheck_copy=None, ptx={}, errors={}, timing={})

    def save():
        res["meta"]["gpu_state_end"] = ts.gpu_state()
        res["meta"]["elapsed_s"] = round(time.time() - t0, 1)
        json.dump(res, open(args.out, "w"), indent=1)

    T = ts.Shape(G, seed=1)
    Ts = ts.Shape(ts.SWA, seed=2, sliding=True)
    T.set_prefix(args.depths[0])
    Ts.set_prefix(ts.SWA["window"])
    inp = Inputs(T, seed=21)
    log("tensors built")

    # ---- launch signatures against the server capture ----
    res["sigcheck"] = [r for r in ts.sigcheck(T, Ts, args.capture, log) if r["path"].startswith("verify/")]
    del Ts
    ts.verify_prepare(T, ts.SHIPPED_VERIFY)
    vk = next(iter(vm._VMLA_CACHE.values()))
    server = [json.loads(line) for line in open(args.capture)]
    server = [r for r in server if r.get("capturing") and r.get("kernel") == "_verify_mla_prefix_stage1"
              and r["kwargs"].get("SLIDING_WINDOW_SIZE") == 0]
    with ts.Recorder() as rec:
        pv_stage1(vk, T, 0)
    mine = json.loads(json.dumps(rec.records[0], default=str))
    assert mine["kwargs"].pop("PV") == 0
    mine["kernel"] = "_verify_mla_prefix_stage1"
    same = any(all(mine[k] == s[k] for k in ("kernel", "grid", "args", "kwargs")) for s in server)
    diff = None
    if not same and server:
        s = server[0]
        diff = {f"{sect}.{k}": [mine[sect].get(k), s[sect].get(k)] for sect in ("args", "kwargs")
                for k in set(mine[sect]) | set(s[sect]) if mine[sect].get(k) != s[sect].get(k)}
        if mine["grid"] != s["grid"]:
            diff["grid"] = [mine["grid"], s["grid"]]
    res["sigcheck_copy"] = dict(identical_to_server_except_PV=same, server_records=len(server), diff=diff,
                                compute_dtype="Q " + mine["args"]["Q"]["dtype"] + ", K/V " + mine["args"]["K_Buffer"]["dtype"]
                                + ", UPCAST_K " + str(mine["kwargs"]["UPCAST_K"]))
    log(f"copy-kernel launch identical to the server capture (PV aside): {same} {diff or ''}")
    save()

    for depth in args.depths:
        T.set_prefix(depth)
        dkey = str(depth)
        per_graph = 1 if depth > 100000 else 4
        calls = args.calls if depth > 100000 else args.calls * 4
        res["errors"][dkey], res["timing"][dkey] = {}, {}
        live_by_tile = {}

        for tile, modes in TILE_PLAN:
            tname = f"{tile[0]}x{tile[1]}x{tile[2]}"
            cfg = dict(block_h=tile[0], block_n=tile[1], warps=tile[2], stages=1, max_splits=40)
            inp.set("random", depth)
            with KernelTap() as tap:
                info = ts.verify_prepare(T, cfg)
            vk = next(iter(vm._VMLA_CACHE.values()))
            active = info["active_splits"]
            tree_kernel = [k for name, k in tap.kernels if name == "_verify_mla_prefix_stage1"][0]
            if depth == args.depths[0]:
                res["ptx"].setdefault(tname, {})["tree"] = ptx_census(tree_kernel)
                log(f"{tname} tree kernel PTX: {res['ptx'][tname]['tree']}")

            # compile every variant once (random inputs), keep the ones that build
            built = []
            for pv in modes:
                row = dict(variant=pk.PV_NAMES[pv], pv=pv, tile=tname, n_keys=depth)
                try:
                    tc = time.time()
                    k = pv_stage1(vk, T, pv)
                    torch.cuda.synchronize()
                    row["compile_s"] = round(time.time() - tc, 1)
                    if depth == args.depths[0]:
                        res["ptx"][tname][str(pv)] = ptx_census(k)
                        res["ptx"][tname][str(pv)]["same_ptx_as_tree"] = (
                            res["ptx"][tname][str(pv)]["ptx_sha1"] == res["ptx"][tname]["tree"]["ptx_sha1"])
                    built.append(pv)
                except Exception as e:
                    msg = " ".join(str(e).split())
                    row["error"] = type(e).__name__ + ": " + (msg if len(msg) < 420 else msg[:120] + " ... " + msg[-300:])
                log(f"depth {depth} {tname} PV {pv}: " + (row.get("error") or f"built in {row['compile_s']} s"
                    + (f", mma {res['ptx'][tname][str(pv)]['mma_instructions']}, shared {res['ptx'][tname][str(pv)]['shared_bytes']} B"
                       if depth == args.depths[0] else "")))
                res["timing"][dkey].setdefault(tname, []).append(row)
            save()

            # ---- errors, every scenario ----
            for sc in SCENARIOS:
                note = inp.set(sc, depth)
                ref, stats = refs_fp64(T, inp.V_true, active)
                tree_full(vk, T)  # the tree kernel on this tile (the shipped call on 8x64x8)
                ship = snapshot(vk, T, active)
                block = dict(scenario=sc, note=note, weights=stats, tile=tname,
                             tree_kernel=dict(stage1_vs_fp64=err(ship[0], ref["e5m2"]["stage1"]),
                                              final_vs_fp64=err(ship[2], ref["e5m2"]["final"])),
                             fp8_storage_of_v=dict(
                                 note="float64 reference with the stored e5m2 V against the same reference with the bf16 V",
                                 stage1=err(ref["e5m2"]["stage1"], ref["bf16"]["stage1"]),
                                 final=err(ref["e5m2"]["final"], ref["bf16"]["final"])),
                             variants={})
                for pv in built:
                    if pv not in pk.VALID_OUTPUT:
                        continue
                    pv_stage1(vk, T, pv)
                    stage2(vk, T)
                    got = snapshot(vk, T, active)
                    block["variants"][str(pv)] = dict(
                        variant=pk.PV_NAMES[pv], finite=bool(torch.isfinite(got[2].float()).all()),
                        bit_identical_stage1=bool(torch.equal(got[0], ship[0])), bit_identical_final=bool(torch.equal(got[2], ship[2])),
                        lse_identical=bool(torch.equal(got[1], ship[1])),
                        stage1_vs_shipped=err(got[0], ship[0]), final_vs_shipped=err(got[2], ship[2]),
                        stage1_vs_fp64=err(got[0], ref["e5m2"]["stage1"]), final_vs_fp64=err(got[2], ref["e5m2"]["final"]),
                    )
                res["errors"][dkey].setdefault(tname, {})[sc] = block
                v = block["variants"]
                log(f"depth {depth} {tname} {sc}: keys that matter {stats['participation_median']:.0f}, tree vs fp64 "
                    f"{block['tree_kernel']['final_vs_fp64']['rel_l2']:.2e}, fp8 V storage {block['fp8_storage_of_v']['final']['rel_l2']:.2e}; "
                    + "; ".join(f"PV{p} vs shipped {v[p]['final_vs_shipped']['rel_l2']:.1e} vs fp64 {v[p]['final_vs_fp64']['rel_l2']:.1e}"
                                + (" =" if v[p]["bit_identical_final"] else "") for p in v))
                del ref
                save()
            inp.set("random", depth)

            # ---- graphs for timing (random inputs; the kernel's time does not depend on the data) ----
            live = []

            def fn_tree(T=T, vk=vk):
                tree_full(vk, T)

            def fn1_tree(T=T, vk=vk):
                tree_stage1(vk, T)

            row = dict(variant="tree kernel" + (" (shipped)" if tile == (8, 64, 8) else ""), pv=None, tile=tname, n_keys=depth)
            res["timing"][dkey][tname].insert(0, row)
            live.append(dict(row=row, g=ts.make_graph(fn_tree, per_graph), g1=ts.make_graph(fn1_tree, per_graph), keep=(fn_tree, fn1_tree, vk)))
            rows = {r["pv"]: r for r in res["timing"][dkey][tname]}
            for pv in built:
                def fn(T=T, vk=vk, pv=pv):
                    pv_stage1(vk, T, pv)
                    stage2(vk, T)

                def fn1(T=T, vk=vk, pv=pv):
                    pv_stage1(vk, T, pv)

                fn()
                torch.cuda.synchronize()
                eager = T.o_ver.clone()
                g, g1 = ts.make_graph(fn, per_graph), ts.make_graph(fn1, per_graph)
                T.o_ver.zero_()
                g.replay()
                torch.cuda.synchronize()
                rows[pv]["graph_replay_equals_eager"] = bool(torch.equal(T.o_ver, eager))
                live.append(dict(row=rows[pv], g=g, g1=g1, keep=(fn, fn1, vk)))
            live_by_tile[tname] = live

        # one round-robin over every variant of every tile at this depth
        live = [e for t in live_by_tile.values() for e in t]
        for e in live:
            e["s"], e["s1"] = [], []
        for rep in range(args.repeats):
            order = live if rep % 2 == 0 else live[::-1]
            for e in order:
                e["s1"].append(ts.time_graph(e["g1"], calls, per_graph))
                e["s"].append(ts.time_graph(e["g"], calls, per_graph))
        for e in live:
            e["row"]["calls_per_repeat"] = calls
            e["row"]["stage1_only"] = ts.summarize(e["s1"])
            e["row"]["full_call"] = ts.summarize(e["s"])
        for tname, rows in res["timing"][dkey].items():
            base = rows[0]["stage1_only"]["median_us"]
            for r in rows:
                if "stage1_only" in r:
                    a = r["stage1_only"]
                    log(f"  {depth} {tname:7s} {r['variant'][:62]:62s} stage1 {a['median_us']:8.1f} ({a['min_us']:.0f}-{a['max_us']:.0f}) "
                        f"{100 * (a['median_us'] / base - 1):+6.1f} %  full {r['full_call']['median_us']:8.1f}")
        save()
        del live, live_by_tile
        torch.cuda.empty_cache()
    inp.restore()
    log("done")


if __name__ == "__main__":
    main()
