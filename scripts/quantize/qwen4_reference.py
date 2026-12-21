#!/usr/bin/env python3
"""BF16 reference forward of Qwen/Qwen4-35B-A3B that fits this rig (issue #60, calibrated checkpoint).

The base is 56 B parameters: a 20.5 B-row-entry n-gram table (128 shards on disk), 32.2 B of routed experts stored as
two fused 3-D tensors per layer, and ~3.3 B of everything else. Loading it whole needs ~112 GB. This builds the
transformers reference class (5.26+, `qwen4_moe`) with

  * every non-expert, non-table tensor loaded normally (6.6 GB in BF16),
  * the n-gram table as a memory-mapped row gather over the checkpoint's shards (a forward touches a few
    thousand rows of 160 M),
  * each layer's experts as a memory-mapped view: a forward reads only the experts the router picked, and a hook
    can see the block's input, the routing and every expert's intermediate — which is what a calibrator needs.

Nothing here quantizes. `load_reference()` is the library entry; run as a script for a smoke test:

    python scripts/quantize/qwen4_reference.py --base ~/models-ext/Qwen4-35B-A3B --device cpu \
        --prompt "The capital of France is"

Needs the `quant-qwen4` env (transformers main + tiktoken); the stock `quant` env does not know the architecture.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time

import numpy as np
import torch
from torch import nn


def _header(path: str):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


class Checkpoint:
    """Random access to a sharded safetensors checkpoint without loading it."""

    def __init__(self, base: str):
        self.base = base
        self.index = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
        self._headers: dict[str, tuple[dict, int]] = {}

    def _meta(self, key: str):
        f = os.path.join(self.base, self.index[key])
        if f not in self._headers:
            self._headers[f] = _header(f)
        h, off = self._headers[f]
        return f, h[key], off

    def memmap(self, key: str) -> np.memmap:
        """BF16 tensor as a read-only uint16 memmap of its shape (reinterpret with `bf16()`)."""
        f, meta, off = self._meta(key)
        assert meta["dtype"] == "BF16", (key, meta["dtype"])
        return np.memmap(f, dtype=np.uint16, mode="r", offset=off + meta["data_offsets"][0], shape=tuple(meta["shape"]))

    def tensor(self, key: str) -> torch.Tensor:
        f, meta, off = self._meta(key)
        dt = {"BF16": (np.uint16, torch.bfloat16), "F32": (np.float32, None), "I64": (np.int64, None),
              "F16": (np.float16, None), "I32": (np.int32, None), "BOOL": (np.bool_, None)}[meta["dtype"]]
        a = np.memmap(f, dtype=dt[0], mode="r", offset=off + meta["data_offsets"][0], shape=tuple(meta["shape"]))
        t = torch.from_numpy(np.array(a))
        return t.view(dt[1]) if dt[1] is not None else t


def bf16(a: np.ndarray) -> torch.Tensor:
    """uint16 array (a copy of memmapped BF16 bits) -> bfloat16 tensor."""
    return torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)


class ShardedEmbedding(nn.Module):
    """Row gather over the checkpoint's n-gram shards; stands in for the reference `nn.Embedding(160M, 128)`."""

    def __init__(self, ckpt: Checkpoint, prefix: str, dtype: torch.dtype):
        super().__init__()
        keys = sorted((k for k in ckpt.index if k.startswith(prefix + ".shard_")), key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        self.shards = [ckpt.memmap(k) for k in keys]
        self.rows = self.shards[0].shape[0]
        assert all(s.shape[0] == self.rows for s in self.shards)
        self.num_embeddings = self.rows * len(self.shards)
        self.embedding_dim = self.shards[0].shape[1]
        self.out_dtype = dtype
        # The reference forward reads `.weight.device` to place the ids; the gather itself runs on the host.
        object.__setattr__(self, "weight", torch.empty(0))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        out = np.empty((flat.size, self.embedding_dim), dtype=np.uint16)
        shard = flat // self.rows
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.shards[int(s)][flat[m] % self.rows]
        return bf16(out).to(device=ids.device, dtype=self.out_dtype).reshape(*ids.shape, self.embedding_dim)


class LazyExperts(nn.Module):
    """The reference experts block over memory-mapped weights. Same arithmetic as
    `Qwen4MoeTextExperts.forward`; `observer(layer, expert, x, mid, weight)` is called per routed expert with the
    block input rows, the gate/up product feeding down_proj and the routing weights (calibration hook)."""

    def __init__(self, ckpt: Checkpoint, prefix: str, act_fn, num_experts: int, layer: int, dtype: torch.dtype):
        super().__init__()
        self.gate_up = ckpt.memmap(prefix + ".gate_up_proj")  # [E, 2I, H]
        self.down = ckpt.memmap(prefix + ".down_proj")        # [E, H, I]
        self.act_fn, self.num_experts, self.layer, self.w_dtype = act_fn, num_experts, layer, dtype
        self.observer = None

    def weights(self, e: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        return (bf16(self.gate_up[e]).to(device=device, dtype=self.w_dtype),
                bf16(self.down[e]).to(device=device, dtype=self.w_dtype))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for e in torch.unique(top_k_index).tolist():
            if e >= self.num_experts:
                continue
            token_idx, top_k_pos = torch.where(top_k_index == e)
            x = hidden_states[token_idx]
            w_gu, w_d = self.weights(e, x.device)
            gate, up = nn.functional.linear(x.to(w_gu.dtype), w_gu).chunk(2, dim=-1)
            mid = self.act_fn(gate) * up
            y = nn.functional.linear(mid, w_d)
            w = top_k_weights[token_idx, top_k_pos]
            if self.observer is not None:
                self.observer(self.layer, e, x, mid, w)
            out.index_add_(0, token_idx, (y * w[:, None].to(y.dtype)).to(out.dtype))
        return out


def load_reference(base: str, device: str = "cpu", dtype: torch.dtype | None = None, vision: bool = False):
    """(model, tokenizer, ckpt). dtype defaults to float32 on CPU and bfloat16 on CUDA. `vision=False` leaves the
    vision tower's weights unloaded (text-only forwards)."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

    dtype = dtype or (torch.float32 if device == "cpu" else torch.bfloat16)
    ckpt = Checkpoint(base)
    config = AutoConfig.from_pretrained(base)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(config)
    names = set(model.state_dict().keys())
    skipped = 0
    for key in ckpt.index:
        if key not in names or ".mlp.experts." in key or ".ngram_embedding." in key:
            continue
        if not vision and ".visual." in key:
            skipped += 1
            continue
        t = ckpt.tensor(key)
        set_module_tensor_to_device(model, key, device, value=t, dtype=dtype if t.is_floating_point() else None)
    text = model.model.language_model
    for i, layer in enumerate(text.layers):
        old = layer.mlp.experts
        layer.mlp.experts = LazyExperts(ckpt, f"model.language_model.layers.{i}.mlp.experts", old.act_fn, old.num_experts, i, dtype)
        ple = getattr(layer, "ple", None)
        if ple is not None and hasattr(ple, "ple_embedding"):
            ple.ple_embedding.ngram_embedding = ShardedEmbedding(
                ckpt, f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding", dtype)
    for mod in model.modules():  # buffers created under init_empty_weights are meta tensors
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.is_meta:
                raise RuntimeError(f"buffer {type(mod).__name__}.{bname} was not in the checkpoint")
    model.eval()
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    return model, tok, ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--new-tokens", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    model, tok, _ = load_reference(a.base, a.device)
    print(f"loaded in {time.time() - t0:.0f} s; tokenizer {type(tok).__name__}", flush=True)
    ids = torch.tensor([tok(a.prompt).input_ids], device=a.device)
    print("prompt ids", ids.tolist()[0][:16], flush=True)
    with torch.no_grad():
        for _ in range(a.new_tokens):
            t1 = time.time()
            logits = model(input_ids=ids).logits[0, -1].float()
            top = torch.topk(torch.log_softmax(logits, -1), 5)
            print(f"  step {time.time() - t1:.1f} s  top5: " + ", ".join(f"{tok.decode([i])!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())), flush=True)
            ids = torch.cat([ids, top.indices[:1][None]], dim=1)
    print("continuation:", repr(tok.decode(ids[0].tolist())))


if __name__ == "__main__":
    main()
