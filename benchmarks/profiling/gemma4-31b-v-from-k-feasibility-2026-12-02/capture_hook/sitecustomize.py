"""Real K / V capture from a live gemma4-31b server, without editing the serving tree.

Loaded through PYTHONPATH (python imports `sitecustomize` in every process, including the TP
schedulers). Inert unless GEMMA_VK_CAPTURE_DIR is set. When set it wraps
`sglang.srt.layers.radix_attention.RadixAttention.forward` and, for the full-attention layers named
in GEMMA_VK_LAYERS (default "5,29,59"), on every eager extend (prefill) batch of the target model:

  * before the call: clones q, k, v exactly as Gemma4Attention hands them to the attention layer
    (bf16; q and k after RoPE, k after k_norm * w, v after the scale-free v_norm);
  * after the call: reads back the bytes the pool now holds for this batch's slots
    (token_to_kv_pool.get_key_buffer / get_value_buffer [out_cache_loc]);
  * checks on the GPU that the pool bytes equal torch's own bf16 -> float8_e5m2 cast of k and v, and
    how K relates to c * V on the unrotated / rotated dims (c from GEMMA_VK_C, JSON {layer: c});
  * saves, per batch: v (bf16), pool K and pool V (uint8 = e5m2 bytes), q of the last
    GEMMA_VK_Q_ROWS rows, the slots, and the stats.

Draft-model layers never reach this (their k is None: KV-shared). Nothing is read inside a CUDA-graph
capture. The hook never raises into the server.
"""

import os
import sys

_DIR = os.environ.get("GEMMA_VK_CAPTURE_DIR")

if _DIR:
    import importlib.abc
    import importlib.machinery
    import json

    _LAYERS = {int(x) for x in os.environ.get("GEMMA_VK_LAYERS", "5,29,59").split(",")}
    _C = {int(k): float(v) for k, v in json.loads(os.environ.get("GEMMA_VK_C", "{}")).items()}
    _Q_ROWS = int(os.environ.get("GEMMA_VK_Q_ROWS", "128"))
    _MIN_ROWS = int(os.environ.get("GEMMA_VK_MIN_ROWS", "64"))
    _MAX_ROWS = int(os.environ.get("GEMMA_VK_MAX_ROWS", "70000"))
    _ROT_HALF = 64
    _state = {"rows": {}, "n": 0}

    def _log(obj):
        with open(os.path.join(_DIR, f"hook-{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    def _patch(module):
        import torch

        cls = module.RadixAttention
        orig = cls.forward

        def forward(self, q, k, v, forward_batch, *args, **kwargs):
            take = False
            try:
                save_kv_cache = args[0] if args else kwargs.get("save_kv_cache", True)
                lid = getattr(self, "layer_id", None)
                take = (
                    k is not None
                    and v is not None
                    and save_kv_cache
                    and lid in _LAYERS
                    and k.shape[-1] == 512
                    and forward_batch.forward_mode.is_extend()
                    and not torch.cuda.is_current_stream_capturing()
                    and k.shape[0] >= _MIN_ROWS
                    and _state["rows"].get(lid, 0) < _MAX_ROWS
                )
                if take:
                    kc = k.detach().reshape(k.shape[0], -1, 512).clone()
                    vc = v.detach().reshape(v.shape[0], -1, 512).clone()
                    qc = q.detach().reshape(q.shape[0], -1, 512)[-_Q_ROWS:].clone()
            except Exception as e:
                take = False
                try:
                    _log({"hook_error": "pre: " + repr(e)[:300]})
                except Exception:
                    pass
            out = orig(self, q, k, v, forward_batch, *args, **kwargs)
            if take:
                try:
                    pool = getattr(forward_batch, "token_to_kv_pool", None)
                    if pool is None:
                        pool = module.get_attn_backend().token_to_kv_pool  # the backend this forward just used
                    loc = forward_batch.out_cache_loc
                    kb = pool.get_key_buffer(lid)
                    vb = pool.get_value_buffer(lid)
                    pk = kb[loc].reshape(kc.shape[0], -1, 512)
                    pv = vb[loc].reshape(vc.shape[0], -1, 512)
                    n = kc.shape[0]
                    d = torch.arange(512, device=kc.device)
                    rot = (d < _ROT_HALF) | ((d >= 256) & (d < 256 + _ROT_HALF))
                    st = {
                        "layer": lid, "pid": os.getpid(), "device": str(kc.device), "rows": n,
                        "row_start": _state["rows"].get(lid, 0),
                        "k_shape": list(kc.shape), "k_dtype": str(kc.dtype), "v_dtype": str(vc.dtype),
                        "q_shape": list(q.shape), "pool_dtype": str(kb.dtype), "pool_shape": list(kb.shape),
                        "loc_head": loc[:4].tolist(), "loc_tail": loc[-2:].tolist(),
                        "loc_sequential": bool(((loc[1:] - loc[:-1]) == 1).all().item()),
                    }
                    if pk.dtype == torch.float8_e5m2:
                        st["pool_k_equals_torch_cast"] = float(
                            (pk.view(torch.uint8) == kc.to(torch.float8_e5m2).view(torch.uint8)).float().mean().item())
                        st["pool_v_equals_torch_cast"] = float(
                            (pv.view(torch.uint8) == vc.to(torch.float8_e5m2).view(torch.uint8)).float().mean().item())
                    c = _C.get(lid)
                    if c is not None:
                        kf, vf = kc.float(), vc.float()
                        pred = (vf * c).to(torch.bfloat16).float()  # bf16(c * V_bf16)
                        for name, m in (("unrot", ~rot), ("rot", rot)):
                            a, b = kf[..., m], pred[..., m]
                            nz = b.abs() > 0
                            rel = ((a - b).abs() / b.abs().clamp_min(1e-30))[nz]
                            st[f"{name}_k_eq_bf16_cV_frac"] = float((a == b).float().mean().item())
                            st[f"{name}_k_vs_cV_rel_max"] = float(rel.max().item())
                            st[f"{name}_k_vs_cV_rel_rms"] = float(rel.pow(2).mean().sqrt().item())
                        st["v_rms"] = float(vf.pow(2).mean().sqrt().item())
                        st["v_abs_max"] = float(vf.abs().max().item())
                        st["k_abs_max"] = float(kf.abs().max().item())
                    i = _state["n"]
                    _state["n"] += 1
                    _state["rows"][lid] = _state["rows"].get(lid, 0) + n
                    torch.save(
                        {"stats": st, "v_bf16": vc.cpu(), "pool_k_u8": pk.view(torch.uint8).cpu(),
                         "pool_v_u8": pv.view(torch.uint8).cpu(), "q_last_bf16": qc.cpu(), "loc": loc.cpu()},
                        os.path.join(_DIR, f"cap-{os.getpid()}-L{lid}-{i:04d}.pt"),
                    )
                    _log(st)
                except Exception as e:
                    try:
                        _log({"hook_error": "post: " + repr(e)[:300]})
                    except Exception:
                        pass
            return out

        cls.forward = forward
        _log({"hook": "installed", "pid": os.getpid(), "layers": sorted(_LAYERS), "c": _C})

    def _patch_attn(module):
        """Gemma4Attention.forward: save the qkv_proj input (first rows of the first eager extend batch per layer)."""
        import torch

        cls = module.Gemma4Attention
        orig = cls.forward
        seen = set()

        def forward(self, positions, hidden_states, forward_batch, **kwargs):
            try:
                lid = getattr(self, "layer_id", None)
                if (
                    lid in _LAYERS
                    and lid not in seen
                    and not getattr(self, "is_kv_shared_layer", False)
                    and self.head_dim == 512
                    and hidden_states.shape[0] >= _MIN_ROWS
                    and forward_batch.forward_mode.is_extend()
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    seen.add(lid)
                    torch.save(
                        {"layer": lid, "hidden_bf16": hidden_states[:512].detach().cpu(), "positions": positions[:512].cpu(),
                         "rows_in_batch": int(hidden_states.shape[0]), "k_norm_w": self.k_norm.weight.detach().cpu(),
                         "k_norm_eps": float(self.k_norm.eps), "v_norm_eps": float(self.v_norm.eps),
                         "v_norm_with_scale": bool(self.v_norm.with_scale), "q_norm_w": self.q_norm.weight.detach().cpu(),
                         "num_kv_heads": int(self.num_kv_heads), "num_heads": int(self.num_heads),
                         "rope": repr(self.rotary_emb)[:300]},
                        os.path.join(_DIR, f"hid-{os.getpid()}-L{lid}.pt"),
                    )
                    _log({"hidden_saved": lid, "rows_in_batch": int(hidden_states.shape[0]), "dtype": str(hidden_states.dtype),
                          "rope": repr(self.rotary_emb)[:300]})
            except Exception as e:
                try:
                    _log({"hook_error": "attn: " + repr(e)[:300]})
                except Exception:
                    pass
            return orig(self, positions, hidden_states, forward_batch, **kwargs)

        cls.forward = forward

    _PATCHES = {"sglang.srt.layers.radix_attention": _patch, "sglang.srt.models.gemma4_causal": _patch_attn}

    class _Finder(importlib.abc.MetaPathFinder):
        done = set()

        def find_spec(self, name, path, target=None):
            fn = _PATCHES.get(name)
            if fn is None or name in self.done:
                return None
            self.done.add(name)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                try:
                    fn(module)
                except Exception as e:
                    try:
                        _log({"hook_error": "patch: " + repr(e)[:300]})
                    except Exception:
                        pass

            spec.loader.exec_module = exec_module
            return spec

    try:
        os.makedirs(_DIR, exist_ok=True)
        sys.meta_path.insert(0, _Finder())
    except Exception:
        pass
