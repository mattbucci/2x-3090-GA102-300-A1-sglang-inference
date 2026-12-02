"""Call-shape capture for Triton kernel launches, without editing the serving tree.

Loaded through PYTHONPATH (python imports `sitecustomize` at start-up in every process,
including the spawned TP schedulers). Inert unless GEMMA_TILE_CAPTURE_DIR is set. When
set, it wraps triton's JITFunction.run and, for the kernels named in TARGETS, writes
one JSON line per distinct launch signature: every positional argument (tensors as
dtype / shape / strides / contiguity, scalars by value), the grid, and every keyword
(constexprs, num_warps, num_stages). Nothing is read from a tensor inside a CUDA-graph
capture. Outside a capture, once the bound request is deep, the page-table tensors seen
by the target kernels are summarised once (lengths, split counts, how sequential the
slot table is).
"""

import os
import sys

_DIR = os.environ.get("GEMMA_TILE_CAPTURE_DIR")

TARGETS = {
    "_verify_mla_prefix_stage1",
    "_verify_mla_combine_stage2",
    "_fwd_grouped_kernel_stage1",
    "_fwd_kernel_stage1",
    "_fwd_kernel_stage2",
    "get_num_kv_splits_triton",
}
DEEP = int(os.environ.get("GEMMA_TILE_CAPTURE_DEEP", "200000"))

if _DIR:
    import importlib.abc
    import importlib.machinery

    _seen = set()
    _stash = {}  # signature id -> dict of tensors worth a later value dump
    _dumped = set()
    _calls = {"n": 0}

    def _path():
        return os.path.join(_DIR, f"capture-{os.getpid()}.jsonl")

    def _write(obj):
        import json

        with open(_path(), "a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    def _desc(x):
        import torch

        if torch.is_tensor(x):
            return {
                "tensor": True,
                "dtype": str(x.dtype),
                "shape": list(x.shape),
                "strides": list(x.stride()),
                "contiguous": bool(x.is_contiguous()),
                "device": str(x.device),
            }
        if isinstance(x, (int, float, bool, str)) or x is None:
            return x
        return repr(x)[:120]

    def _capturing():
        import torch

        try:
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False

    def _dump_values():
        """Outside a capture: summarise stashed page tables once the request is deep."""
        import torch

        for sig, st in list(_stash.items()):
            if sig in _dumped:
                continue
            indptr = st.get("kv_indptr")
            idx = st.get("kv_indices")
            if indptr is None or idx is None:
                continue
            try:
                n = int(indptr[1].item()) - int(indptr[0].item())
            except Exception:
                continue
            if n < st.get("deep", DEEP):
                continue
            _dumped.add(sig)
            start = int(indptr[0].item())
            sl = idx[start : start + n].to(torch.int64)
            d = sl[1:] - sl[:-1]
            out = {
                "values_for": sig,
                "kernel": st["kernel"],
                "kv_len": n,
                "kv_indptr_head": indptr[:2].tolist(),
                "kv_indices_dtype": str(idx.dtype),
                "kv_indices_min": int(sl.min().item()),
                "kv_indices_max": int(sl.max().item()),
                "frac_step_plus1": float((d == 1).float().mean().item()),
                "n_breaks": int((d != 1).sum().item()),
                "head": sl[:8].tolist(),
                "tail": sl[-8:].tolist(),
            }
            br = torch.nonzero(d != 1).flatten()[:16]
            out["first_breaks_at"] = br.tolist()
            out["first_break_jumps"] = d[br].tolist()
            for k in ("num_kv_splits", "qo_indptr"):
                t = st.get(k)
                if t is not None:
                    try:
                        out[k + "_head"] = t.flatten()[:4].tolist()
                    except Exception:
                        pass
            _write(out)

    def _patch(module):
        JIT = module.JITFunction
        orig = JIT.run

        def run(self, *args, grid, warmup, **kwargs):
            try:
                name = getattr(self, "__name__", None) or getattr(
                    getattr(self, "fn", None), "__name__", "?"
                )
                if name in TARGETS:
                    import json

                    names = list(getattr(self, "arg_names", []))
                    pos = {}
                    for i, a in enumerate(args):
                        pos[names[i] if i < len(names) else f"arg{i}"] = _desc(a)
                    kw = {k: _desc(v) for k, v in kwargs.items()}
                    cap = _capturing()
                    rec = {
                        "kernel": name,
                        "grid": list(grid) if isinstance(grid, (tuple, list)) else repr(grid),
                        "args": pos,
                        "kwargs": kw,
                        "capturing": cap,
                    }
                    key = json.dumps(rec, sort_keys=True, default=str)
                    if key not in _seen:
                        _seen.add(key)
                        rec["sig"] = len(_seen)
                        rec["pid"] = os.getpid()
                        _write(rec)
                        allv = dict(zip(names, args))
                        allv.update(kwargs)
                        st = {"kernel": name, "deep": DEEP}
                        for k_src, k_dst in (
                            ("kv_indptr", "kv_indptr"),
                            ("kv_indices", "kv_indices"),
                            ("num_kv_splits", "num_kv_splits"),
                            ("qo_indptr", "qo_indptr"),
                        ):
                            if k_src in allv:
                                st[k_dst] = allv[k_src]
                        if name in ("_verify_mla_prefix_stage1", "_fwd_grouped_kernel_stage1"):
                            # sliding-window rails never reach DEEP keys; dump them at >= 512
                            sw = kwargs.get("SLIDING_WINDOW_SIZE", 0) or 0
                            if sw:
                                st["deep"] = 512
                            _stash[len(_seen)] = st
                _calls["n"] += 1
                if _stash and len(_dumped) < len(_stash) and _calls["n"] % 25 == 0 and not _capturing():
                    _dump_values()
            except Exception as e:  # never disturb the server
                try:
                    _write({"hook_error": repr(e)[:300]})
                except Exception:
                    pass
            return orig(self, *args, grid=grid, warmup=warmup, **kwargs)

        JIT.run = run
        _write({"hook": "installed", "pid": os.getpid(), "argv0": sys.argv[:1]})

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "triton.runtime.jit":
                return None
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                try:
                    _patch(module)
                except Exception as e:
                    try:
                        _write({"hook_error": "patch: " + repr(e)[:300]})
                    except Exception:
                        pass

            spec.loader.exec_module = exec_module
            return spec

    try:
        os.makedirs(_DIR, exist_ok=True)
        sys.meta_path.insert(0, _Finder())
    except Exception:
        pass
