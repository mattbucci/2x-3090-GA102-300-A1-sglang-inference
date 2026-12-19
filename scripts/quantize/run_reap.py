#!/usr/bin/env python3
"""Homegrown REAP (Router-aware Expert Pruning, arxiv:2510.13999) — pure
pytorch + transformers, no vLLM dependency.

Algorithm (per-layer):
  1. Forward `--num-samples` calibration prompts through the BF16 model.
  2. On each MoE layer, observe the routing (which experts every token goes
     to, and with what gate weight) and each routed expert's per-token output
     L2 norm.
  3. For each expert E in layer L: accumulate its saliency as
        S_{L,E} = sum_t (gate_t_E * ||expert_E(x_t)||_2)
     summing only over tokens that routed to expert E (top-k routing).
  4. Per layer, keep the top-`--keep-experts` highest-saliency experts;
     drop the rest.
  5. Re-pack the model: the experts (a ModuleList, or fused [num_experts, ...]
     stacks) are filtered to the survivors; every per-expert router tensor is
     sliced to the same set. The config's expert count is updated.
  6. Write `reap_report.json` (survivors + saliency) to the save dir BEFORE any
     reload or save, so a failed save never re-runs the observation pass
     (`--survivors-from <report>` resumes from it).
  7. Save the pruned BF16 + tokenizer + processor. Two save stages:
       * `reload` — reload the model on the CPU, prune in place, save_pretrained
         (needs host RAM > the BF16 checkpoint). The saved shard headers are
         then checked against the source's: a source tensor that is missing,
         renamed or reshaped fails the run (`verify_saved_layout`);
       * `stream` — slice the safetensors shards directly (router rows + expert
         rows per layer), never instantiating the model: peak RAM = one shard.
         Every other tensor and every side file is copied as stored.
     `--save-mode auto` picks `stream` when the checkpoint would not fit in
     RAM, ships its own model code (`auto_map`; `reload` is refused for it) or
     holds an MTP head (`mtp.*`, which a reload save drops).

Compared to Cerebras's REAP tool (github.com/CerebrasResearch/reap), this
implementation:
  * pure pytorch — no vLLM dependency (their tool requires vLLM 0.10 pinned)
  * controls memory via explicit `max_memory` per device (their tool uses
    accelerate's auto split which OOMs on R9700 with Coder-30B)
  * per-layer pruning (matches the Cerebras paper)
  * router renormalization is implicit (softmax over surviving rows)
  * saliency is the SUM over routed tokens (the paper takes the mean over the
    tokens an expert is active on); `reap_report.json` also carries the routed
    token counts, so the mean is `saliency / routed_tokens` without re-observing

Arch coverage — an MoE block is any `.layers.<L>` module, or a direct child of
one, that owns a router (`gate` / `router`) and `experts`:
  * Qwen3Moe (Coder-30B-A3B etc.) — `layers.<L>.mlp`; shipped
    Coder-30B-A3B-REAP path. ✅
  * Qwen3_5Moe (Qwen3.5/3.6, incl. Qwen3.6-35B-A3B) — ✅ via the companion
    `qwen3_5moe_unfused_experts.py` (fused-3-D experts) + the custom
    `Qwen3_5MoeTopKRouter` tuple-output handling in the saliency hook below.
    Composite (vision) checkpoints load through `pick_model_class` so the
    vision tower survives, and expert counts are read/written on the text
    config (`read_expert_counts` / `set_expert_counts`).
    The base's MTP draft head (`mtp.*`, with an MoE block of its own) is not
    loaded by transformers: only the stream stage keeps it, and it cuts that
    block with the survivors of the same-numbered layer, unobserved
    (`_SIDE_STACKS`).
    Miniature-validated by `test_qwen3_5moe_unfuse.py`; on-box run pending.
  * Gemma 4 A4B (26B) — every decoder layer runs a dense `mlp` and, in
    parallel, a `router` + `experts` pair owned by the layer itself; only the
    MoE half is prunable. The experts are fused 3-D stacks on disk and in
    memory (`experts.gate_up_proj`, `experts.down_proj`), so there is no
    unfuse helper: the stock class loads, is observed through its own experts
    forward, and saves. Router rows are `router.proj.weight` and
    `router.per_expert_scale` (`router.scale` is per hidden unit — untouched).
    Miniature-validated by `test_reap_gemma4.py`; on-box run pending.
  * Nemotron-H (Nemotron-3-Nano, Mamba2 hybrid) — only the `moe` entries of
    `layers_block_type` (`E` in `hybrid_override_pattern`) carry experts, as
    `layers.<L>.mixer`; Mamba2 and attention mixers have none and are never
    touched, nor is `mixer.shared_experts`. Per-expert keys on disk; two
    in-memory layouts, both handled: the transformers-native class (fused
    stacks, bridged by its own conversion mapping) and the checkpoint's remote
    code (a per-expert ModuleList). For the Omni wrapper the observation
    pass loads the language model alone, through transformers' own class and
    `key_mapping` (`language_model_loader`): the wrapper needs its vision
    tower's code from another hub repo, and a text-only pass never runs the
    towers. `--whole-model` loads the wrapper instead; its forward needs image
    inputs, so observation then drives its `language_model`
    (`text_forward_module`). Remote-code checkpoints save
    through the stream stage only: transformers 5.5's save_pretrained re-keys
    a remote-code `nemotron_h` model through its built-in conversion mapping
    (`embeddings.weight` → `embedding.weight`, the first `model.` of every key
    → `backbone.`), which the same remote code then cannot load.
    Miniature-validated by `test_reap_nemotron_h.py`; on-box run pending.

Per-expert ModuleLists under `.mlp` (the Qwen unfuse helpers) are observed
with forward hooks on `gate` and each `experts.<i>.down_proj`; fused stacks
and Nemotron-H's remote code are observed token-exactly (see
`REAPSaliencyTracker`).

This file, `test_qwen3_5moe_unfuse.py` and `qwen3_5moe_unfused_experts.py` are
kept byte-identical across the 3090 and R9700 repos: the helper directory is
resolved by file presence (`ream-patches/` first, then `patches/`).

Usage (text-only):
    conda activate quant  # (any env with transformers + accelerate + datasets)
    CUDA_VISIBLE_DEVICES=0,1 python scripts/quantize/run_reap.py \\
        --model ~/AI/models/Qwen3-Coder-30B-A3B-BF16 \\
        --save-path ~/AI/models/Qwen3-Coder-30B-A3B-REAP-BF16 \\
        --keep-experts 96 \\
        --dataset theblackcat102/evol-codealpaca-v1 \\
        --num-samples 1024

`--preflight` (CPU, config + safetensors headers only) first, on any arch.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# Apply the unfused-experts monkey-patches BEFORE from_pretrained.
# Required for the Qwen layouts so per-expert nn.Modules survive. Gemma 4 and
# Nemotron-H need none: their stock classes load the checkpoint as stored.
_REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_HELPER_DIRS = ("ream-patches", "patches")
_HELPER_MARKERS = ("qwen3_5moe_unfused_experts.py", "qwen3moe_unfused_experts.py")


def resolve_patch_dir(repo_dir=_REPO_DIR):
    """First helper dir that CONTAINS an unfuse helper file, or None.

    Keyed on the file, not the directory: both repos have a `ream-patches/`
    dir, but the 3090 repo keeps the helpers in `patches/` and the R9700 repo
    in `ream-patches/`. The Qwen3_5Moe helper wins over the Qwen3Moe one so a
    repo carrying them in different dirs still resolves the newer layout."""
    for marker in _HELPER_MARKERS:
        for d in _HELPER_DIRS:
            if os.path.isfile(os.path.join(repo_dir, d, marker)):
                return os.path.join(repo_dir, d)
    return None


# REAP_NO_UNFUSE=1 leaves the Qwen expert stacks fused (the fused-stack observer handles them). Needed with GPU
# placement: the unfuse bridge re-fuses on every state_dict() call, on the weights' own device, and accelerate's
# dispatch calls state_dict() -- a second copy of every expert on a card already filled to its cap.
_PATCH_DIR = None if os.environ.get("REAP_NO_UNFUSE") == "1" else resolve_patch_dir()
if _PATCH_DIR is not None:
    sys.path.insert(0, _PATCH_DIR)
    # Qwen3Moe (Coder-30B etc.) — ships unfused per-expert weights on disk.
    try:
        import qwen3moe_unfused_experts  # noqa: F401
        print("[run_reap] Qwen3MoeExperts → unfused per-expert ModuleList")
    except ImportError as e:
        print(f"[run_reap] note: qwen3moe unfuse patch not applied: {e}")
    # Qwen3_5Moe (Qwen3.5/3.6, incl. Qwen3.6-35B-A3B) — ships FUSED 3-D experts;
    # this patch adds the load-split + save-fuse bridging hooks.
    try:
        import qwen3_5moe_unfused_experts  # noqa: F401
        print("[run_reap] Qwen3_5MoeExperts → unfused per-expert ModuleList (fused-ckpt bridged)")
    except ImportError as e:
        print(f"[run_reap] note: qwen3_5moe unfuse patch not applied: {e}")
    # transformers pre-sizes the GPU allocator from the checkpoint's key names (a speed-up only). With the
    # unfuse bridge the model holds per-expert modules where the checkpoint has fused stacks, so that lookup
    # raises on the first fused key and the load dies before reading a tensor: skip the warm-up then.
    try:
        import transformers.modeling_utils as _mu
        _warmup = _mu.caching_allocator_warmup

        def _warmup_or_skip(*a, **k):
            try:
                return _warmup(*a, **k)
            except AttributeError as e:
                print(f"[run_reap] allocator warm-up skipped ({str(e)[:90]})")

        _mu.caching_allocator_warmup = _warmup_or_skip
    except (ImportError, AttributeError):
        pass
else:
    print(f"[run_reap] note: no unfuse helper found under {_HELPER_DIRS} — Qwen experts stay fused stacks and "
          f"go through the fused-stack observer, not the shipped per-expert path (Gemma 4 / Nemotron-H need no helper)")


def _text_config(config):
    """The config level that owns the MoE fields: `text_config` on composite
    (vision) configs, `llm_config` on the Nemotron-3-Nano-Omni wrapper, the
    config itself otherwise."""
    get = getattr(config, "get_text_config", None)
    tc = get() if callable(get) else getattr(config, "text_config", None)
    if tc is None or tc is config:
        tc = getattr(config, "llm_config", None) or tc
    return tc if tc is not None else config


def pick_model_class(config):
    """Loader for `config`: composite configs (a `vision_config` sub-config) go
    through AutoModelForImageTextToText so the vision tower is loaded and
    saved; AutoModelForCausalLM would extract `text_config` and silently drop
    it from the pruned checkpoint. A remote-code composite that registers no
    image-text loader in its `auto_map` (Nemotron-3-Nano-Omni: AutoModel /
    AutoModelForCausalLM only, and that class is the whole wrapper) loads
    through AutoModelForCausalLM."""
    auto_map = getattr(config, "auto_map", None) or {}
    if getattr(config, "vision_config", None) is not None and (
            not auto_map or "AutoModelForImageTextToText" in auto_map):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def uses_remote_code(config):
    """True when the checkpoint names its own Python classes (`auto_map`) at the
    top or the text level: it loads with trust_remote_code, and only the
    stream save stage writes it back as it was read."""
    return bool(getattr(config, "auto_map", None) or getattr(_text_config(config), "auto_map", None))


# Where a remote-code wrapper keeps its language model, in the module tree and
# so in the tensor names: `self.language_model = <LM class>(config.llm_config)`.
_WRAPPED_LM = "language_model"
_NOT_NATIVE_FIELDS = ("auto_map", "architectures", "model_type", "transformers_version", "_name_or_path")


def language_model_loader(config, src=None):
    """What loads the language model of a wrapper checkpoint on its own:
    `(model class, config, key_mapping)`, or None when the checkpoint is not
    such a wrapper (then the whole model is loaded, as `pick_model_class` says).

    The Nemotron-3-Nano-Omni wrapper is remote code around a vision tower
    (C-RADIO, whose own code and dependencies live in another hub repo), a sound
    encoder and a `nemotron_h` language model configured under `llm_config`.
    The observation pass feeds text, so it runs the language model only, and the
    stream save stage never builds a model: the towers and the wrapper class are
    not needed. transformers' own class for the `llm_config` model type takes
    the `language_model.*` tensors through `key_mapping`; the other tensors come
    back as unused and are copied by the stream stage.

    Conditions: a remote-code top-level config (`auto_map`) with an
    `llm_config` whose `model_type` transformers has a causal-LM class for, and
    — when `src` is a local checkpoint — tensors under `language_model.`. The
    remote sub-config's values (its defaults included) are handed to the native
    config class as they stand."""
    tc = getattr(config, "llm_config", None)
    if tc is None or not getattr(config, "auto_map", None):
        return None
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    model_type = getattr(tc, "model_type", None)
    if model_type not in CONFIG_MAPPING:
        return None
    native = CONFIG_MAPPING[model_type]
    if native not in AutoModelForCausalLM._model_mapping:
        return None
    if src is not None and not any(key.startswith(_WRAPPED_LM + ".") for shard in _shard_names(src)
                                   for key in _shard_header(os.path.join(src, shard))):
        return None
    # to_dict() names the fields; the live attribute is the value (to_dict writes an infinity as a JSON-safe dict)
    fields = {k: getattr(tc, k, v) for k, v in tc.to_dict().items() if k not in _NOT_NATIVE_FIELDS}
    return AutoModelForCausalLM, native(**fields), {rf"^{_WRAPPED_LM}\.": ""}


_COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")
_TOPK_KEYS = ("num_experts_per_tok", "top_k_experts")


def read_expert_counts(config):
    """(num_experts, top_k) from the level that owns them. On the Qwen3.6-35B
    composite the top level carries neither (text_config: 256 / 8). Gemma 4
    names them `num_experts` / `top_k_experts`, Nemotron-H `n_routed_experts`
    / `num_experts_per_tok`."""
    tc = _text_config(config)
    num_experts = top_k = None
    for level in (tc, config):
        if not num_experts:
            num_experts = next((v for v in (getattr(level, k, None) for k in _COUNT_KEYS) if v), None)
        if not top_k:
            top_k = next((v for v in (getattr(level, k, None) for k in _TOPK_KEYS) if v), None)
    if not num_experts or not top_k:
        raise ValueError(
            f"{type(config).__name__}: no num_experts / num_experts_per_tok at the text or top "
            f"config level (got {num_experts} / {top_k}) — not an MoE config this tool knows")
    return int(num_experts), int(top_k)


def set_expert_counts(config, keep):
    """Write the pruned expert count at every config level that carries it
    (text_config always when it owns the field; the top level too when it
    mirrors it). Returns the (level, key) pairs written; raises if none."""
    written = []
    tc = _text_config(config)
    levels = [("text", tc)] if tc is not config else []
    levels.append(("top", config))
    for label, level in levels:
        for key in _COUNT_KEYS:
            if getattr(level, key, None) is not None:
                setattr(level, key, int(keep))
                written.append((label, key))
    if not written:
        raise ValueError(f"{type(config).__name__}: no expert-count field to update")
    return written


def expected_moe_layers(config):
    """Layer indices the config says carry an MoE block, or None when it cannot
    tell. A Nemotron-H hybrid lists one block type per layer
    (`layers_block_type`, from `hybrid_override_pattern`: M = Mamba2,
    * = attention, E = MoE) and only its `moe` entries have experts. Elsewhere
    every decoder layer does, minus Qwen3Moe's `mlp_only_layers` /
    `decoder_sparse_step` exceptions."""
    tc = _text_config(config)
    types = getattr(tc, "layers_block_type", None)
    if types:
        return [i for i, t in enumerate(types) if t == "moe"]
    pattern = getattr(tc, "hybrid_override_pattern", None)
    if isinstance(pattern, str) and pattern:
        return [i for i, c in enumerate(pattern) if c == "E"]
    n = getattr(tc, "num_hidden_layers", None)
    if not n:
        return None
    if getattr(tc, "enable_moe_block", True) is False:
        return []
    dense = set(getattr(tc, "mlp_only_layers", None) or ())
    step = getattr(tc, "decoder_sparse_step", None) or 1
    return [i for i in range(n) if i not in dense and (i + 1) % step == 0]


def text_forward_module(model):
    """The module the text-only observation pass drives with `input_ids`: the
    model itself, unless its forward has a required argument other than
    `input_ids` — the Nemotron-3-Nano-Omni wrapper requires `pixel_values`
    (and dereferences `image_flags`) — in which case its `language_model`,
    which owns every MoE layer."""
    params = list(inspect.signature(type(model).forward).parameters.values())[1:]  # drop self
    required = [p.name for p in params if p.default is p.empty and p.name != "input_ids"
                and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if not required:
        return model
    lm = getattr(model, "language_model", None)
    if isinstance(lm, torch.nn.Module):
        return lm
    raise RuntimeError(f"{type(model).__name__}.forward requires {required} and the model has no "
                       f"`language_model` to run a text-only observation pass through")


def _input_device(module):
    """Device for `input_ids`: the first parameter that is actually loaded.
    Offloaded parameters sit on `meta`; accelerate's hooks move the inputs on
    from wherever they start."""
    for p in module.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def write_report(save_path, report):
    """Atomic reap_report.json write (tmp + rename)."""
    os.makedirs(save_path, exist_ok=True)
    path = os.path.join(save_path, "reap_report.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, path)
    return path


def load_survivors(report_path):
    """survivors_per_layer ({int layer: [expert idx]}) from a reap_report.json."""
    with open(report_path) as f:
        report = json.load(f)
    return {int(L): sorted(int(e) for e in keep) for L, keep in report["survivors_per_layer"].items()}, report


def _check_survivors(survivors, num_experts):
    """Every layer keeps the same number of distinct, in-range experts, listed
    ascending: the config carries one count, and the in-place and slicing
    prunes only agree on the expert order when it is ascending."""
    sizes = sorted({len(keep) for keep in survivors.values()})
    if len(sizes) != 1 or sizes[0] < 1:
        raise ValueError(f"survivors keep {sizes} experts across layers — one count per model is required")
    for L, keep in survivors.items():
        if list(keep) != sorted(set(keep)) or keep[0] < 0 or keep[-1] >= num_experts:
            raise ValueError(f"layer {L}: survivors must be distinct, ascending and in [0, {num_experts})")


# On-disk MoE keys, one entry per owner layout: (owner suffix under
# `.layers.<L>`, router tensors, fused expert stacks). Router tensors and fused
# stacks are sliced on their first (expert) dim; per-expert keys
# (`experts.<i>.*`) are dropped or renumbered. Explicit on purpose — Gemma 4's
# `router.scale` is [hidden] and its dense `mlp.*`, Nemotron-H's
# `mixer.shared_experts.*` and its Mamba2 / attention `mixer.*` keys must never
# match. The same names match the in-memory state-dict keys.
_DISK_LAYOUTS = (
    (r"\.mlp", ("gate.weight", "gate.bias"), ("gate_up_proj", "down_proj")),                      # Qwen3Moe / Qwen3_5Moe
    (r"", ("router.proj.weight", "router.per_expert_scale"), ("gate_up_proj", "down_proj")),      # Gemma 4
    (r"\.mixer", ("gate.weight", "gate.e_score_correction_bias"), ("up_proj", "down_proj")),      # Nemotron-H
)
_MOE_KEY_RES = tuple(
    re.compile(rf"^(?P<prefix>.*\.layers\.(?P<layer>\d+){owner})\."
               rf"(?:(?P<router>{'|'.join(re.escape(r) for r in routers)})"
               rf"|experts\.(?P<stack>{'|'.join(stacks)})"
               rf"|experts\.(?P<expert>\d+)\.(?P<rest>.+))$")
    for owner, routers, stacks in _DISK_LAYOUTS)


def _match_moe_key(key):
    """Match of `key` against the MoE key layouts, or None for any other tensor."""
    for rx in _MOE_KEY_RES:
        m = rx.match(key)
        if m:
            return m
    return None


def _shard_names(path):
    return sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))


def _shard_header(path):
    """{tensor name: {"dtype", "shape", "data_offsets"}} of one safetensors
    file. Reads the JSON header only (an 8-byte little-endian length, then the
    JSON) — no tensor data, whatever the file size."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    return header


# Top-level key prefixes of a module that sits beside the model's layer stack
# and has an MoE block of its own: the MTP draft head of Qwen3.5 / 3.6
# checkpoints (`mtp.layers.<i>.mlp.*`, a full router + expert set — on the
# Qwen3.6-35B-A3B base 19 `mtp.*` tensors, 3 of them per-expert). transformers'
# Qwen3.5 classes drop `mtp.*` at load (`_keys_to_ignore_on_load_unexpected`):
# the block is never observed, and a reload save does not write the head at
# all. A serving stack that builds it sizes its experts from the same config
# count, so the stream stage cuts it to the survivors of the same-numbered
# layer of the model's own stack — a choice of experts no saliency backs.
_SIDE_STACKS = ("mtp",)


def _side_stack(key):
    """The side stack (`_SIDE_STACKS`) a tensor or module name is under, or None."""
    root = key.split(".", 1)[0]
    return root if root in _SIDE_STACKS else None


def side_stack_keys(src):
    """Tensor names of a checkpoint that sit under a side stack, from the shard
    headers alone."""
    return sorted(key for shard in _shard_names(src) for key in _shard_header(os.path.join(src, shard))
                  if _side_stack(key))


def stream_prune_checkpoint(src, dst, survivors, num_experts, max_shard_bytes=2 * 1024**3):
    """Prune a safetensors checkpoint shard by shard without building the model.

    Per MoE layer in `survivors`: the router tensors with one row per expert
    (`mlp.gate.weight` / `.bias`; Gemma 4 `router.proj.weight` /
    `router.per_expert_scale`; Nemotron-H `mixer.gate.weight` /
    `.e_score_correction_bias`) and the fused expert stacks
    (`experts.gate_up_proj` / `.up_proj` / `.down_proj`, first dim = experts)
    are `index_select`ed to the survivors; per-expert keys (`experts.<i>.*`,
    the unfused on-disk layout) are dropped or renumbered.
    Every other tensor is copied. config.json gets the new count at each level
    that carries one; all non-weight files (tokenizer, chat template,
    preprocessor configs, remote-code modules) are copied verbatim — the
    tokenizer is not re-saved, so the chat template ships byte-identical.
    Peak RAM ≈ one shard.

    An MoE block of a side stack (`_SIDE_STACKS`: the Qwen3.5 / 3.6 MTP draft
    head, `mtp.layers.<i>.mlp`) is cut with the survivors of layer `<i>` of the
    model's own stack, so its expert count follows the config; nothing was
    observed for it. The returned summary lists these under `side_blocks`.

    Raises — before anything is written — unless the MoE layers found in the
    shard headers are exactly the layers in `survivors`, each with a router and
    experts: the silent failure mode is an unpruned save under a pruned config.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if src == dst:
        raise ValueError("stream prune needs a save path different from the source")
    shards = _shard_names(src)
    if not shards:
        raise FileNotFoundError(f"no .safetensors shards under {src}")
    _check_survivors(survivors, num_experts)
    found = scan_checkpoint_layout(src, num_experts)
    bad = sorted(L for L in survivors if not (found.get(L, {}).get("gate") and found.get(L, {}).get("experts")))
    if bad:
        raise RuntimeError(f"stream prune sliced no router and/or experts for layers {bad[:8]} — "
                           f"key layout not recognised; refusing to write a pruned config")
    unpruned = sorted(set(found) - set(survivors))
    if unpruned:
        raise RuntimeError(f"layers {unpruned[:8]} carry MoE keys but have no survivors — refusing to "
                           f"leave them unpruned under a pruned config")
    os.makedirs(dst, exist_ok=True)
    keep_t = {L: torch.tensor(keep, dtype=torch.long) for L, keep in survivors.items()}
    renumber = {L: {old: new for new, old in enumerate(keep)} for L, keep in survivors.items()}
    sliced = {L: {"gate": 0, "experts": 0} for L in survivors}

    out, out_bytes, out_files, weight_map, total = {}, 0, [], {}, 0

    def flush():
        nonlocal out, out_bytes
        if not out:
            return
        name = f"model-{len(out_files) + 1:05d}.safetensors.part"
        save_file(out, os.path.join(dst, name), metadata={"format": "pt"})
        out_files.append((name, list(out)))
        out, out_bytes = {}, 0

    for shard in shards:
        with safe_open(os.path.join(src, shard), framework="pt") as f:
            for key in f.keys():
                m = _match_moe_key(key)
                L = int(m.group("layer")) if m else None
                if m and m.group("expert") is not None:
                    old = int(m.group("expert"))
                    if old not in renumber[L]:
                        continue  # pruned expert: never read
                    t = f.get_tensor(key)
                    key = f"{m.group('prefix')}.experts.{renumber[L][old]}.{m.group('rest')}"
                    sliced[L]["experts"] += 1
                elif m:
                    t = f.get_tensor(key)
                    if t.shape[0] != num_experts:
                        raise RuntimeError(f"{key}: first dim {t.shape[0]} != num_experts {num_experts}")
                    t = t.index_select(0, keep_t[L]).contiguous()
                    sliced[L]["gate" if m.group("router") else "experts"] += 1
                else:
                    t = f.get_tensor(key)
                nbytes = t.numel() * t.element_size()
                if out and out_bytes + nbytes > max_shard_bytes:
                    flush()
                out[key] = t
                out_bytes += nbytes
                total += nbytes
    flush()

    bad = sorted(L for L, c in sliced.items() if not (c["gate"] and c["experts"]))
    if bad:
        raise RuntimeError(f"stream prune sliced no router and/or experts for layers {bad[:8]} — "
                           f"key layout not recognised; refusing to write a pruned config")

    n = len(out_files)
    for i, (part, keys) in enumerate(out_files, 1):
        final = "model.safetensors" if n == 1 else f"model-{i:05d}-of-{n:05d}.safetensors"
        os.replace(os.path.join(dst, part), os.path.join(dst, final))
        for k in keys:
            weight_map[k] = final
    if n > 1:
        with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)

    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    keep_n = len(next(iter(survivors.values())))
    written = []
    for label, level in (("text", cfg.get("text_config")), ("llm", cfg.get("llm_config")), ("top", cfg)):
        if not isinstance(level, dict):
            continue
        for key in _COUNT_KEYS:
            if level.get(key) is not None:
                level[key] = keep_n
                written.append((label, key))
    if not written:
        raise RuntimeError(f"config.json carries none of {_COUNT_KEYS} at the text, llm or top level")
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    skip = {"config.json", "model.safetensors.index.json", "reap_report.json"}
    copied = []
    for name in sorted(os.listdir(src)):
        path = os.path.join(src, name)
        if name in skip or name.endswith(".safetensors") or name.startswith(".") or not os.path.isfile(path):
            continue
        shutil.copy2(path, os.path.join(dst, name))
        copied.append(name)
    return {"shards": n, "tensors": len(weight_map), "total_bytes": total,
            "config_levels_written": written, "files_copied": copied,
            "side_blocks": {owner: L for L, c in sorted(found.items()) for owner in c["side"]}}


def scan_checkpoint_layout(src, num_experts):
    """Header-only scan (no tensor data read) of the MoE keys the stream stage
    will slice. Returns {layer: {"gate": n, "experts": n, "owner": key prefix,
    "fused": bool, "side": [key prefixes]}} for the model's own layer stack —
    `fused`: stacks with a leading expert dim, vs per-expert keys; `side`: the
    MoE blocks of a side stack (`_SIDE_STACKS`) with the same layer number,
    which the stream stage cuts with this layer's survivors. Raises on a fused
    stack / router whose first dim is not `num_experts`, on a per-expert tensor
    (`experts.<i>.<name>`) that is not present for exactly experts
    0..num_experts-1, on a layer index claimed by two owners, and on a side
    block that lacks a router or experts or has no same-numbered MoE layer."""
    blocks, expert_ids = {}, {}
    for shard in _shard_names(src):
        for key, meta in _shard_header(os.path.join(src, shard)).items():
            m = _match_moe_key(key)
            if not m:
                continue
            owner = m.group("prefix")
            b = blocks.setdefault(owner, {"layer": int(m.group("layer")), "gate": 0, "experts": 0, "fused": None})
            if m.group("expert") is None:
                shape = meta["shape"]
                if not shape or shape[0] != num_experts:
                    raise RuntimeError(f"{key}: first dim {shape[0] if shape else None} != num_experts {num_experts}")
            else:
                expert_ids.setdefault((owner, m.group("rest")), set()).add(int(m.group("expert")))
            if m.group("router"):
                b["gate"] += 1
                continue
            b["experts"] += 1
            fused = m.group("stack") is not None
            if b["fused"] not in (None, fused):
                raise RuntimeError(f"layer {b['layer']} mixes fused expert stacks and per-expert keys under {owner}")
            b["fused"] = fused
    for (owner, rest), ids in sorted(expert_ids.items()):
        if ids != set(range(num_experts)):
            raise RuntimeError(f"layer {blocks[owner]['layer']}: per-expert keys `{owner}.experts.<i>.{rest}` cover "
                               f"{len(ids)} experts (max index {max(ids)}), not exactly 0..{num_experts - 1}")
    layers = {}
    for owner, b in blocks.items():
        if _side_stack(owner):
            continue
        L = b["layer"]
        if L in layers:
            raise RuntimeError(f"layer {L} has MoE keys under both {layers[L]['owner']} and {owner}")
        layers[L] = {"gate": b["gate"], "experts": b["experts"], "owner": owner, "fused": b["fused"], "side": []}
    for owner, b in sorted(blocks.items()):
        if not _side_stack(owner):
            continue
        if not (b["gate"] and b["experts"]):
            raise RuntimeError(f"{owner}: an MoE block beside the layer stack with "
                               f"{'no router' if not b['gate'] else 'no expert'} keys this tool knows")
        if b["layer"] not in layers:
            raise RuntimeError(f"{owner}: an MoE block beside the layer stack, which has no MoE layer "
                               f"{b['layer']} whose survivors it could be cut with")
        layers[b["layer"]]["side"].append(owner)
    return layers


def expected_pruned_layout(src, survivors):
    """{tensor name: (dtype, shape)} a faithful prune of `src` holds, from the
    shard headers alone: the survivors' per-expert keys renumbered 0..K-1,
    router tensors and fused stacks cut to K on the expert dim, every other
    tensor as stored."""
    renumber = {L: {old: new for new, old in enumerate(keep)} for L, keep in survivors.items()}
    want = {}
    for shard in _shard_names(src):
        for key, meta in _shard_header(os.path.join(src, shard)).items():
            shape = list(meta["shape"])
            m = _match_moe_key(key)
            if m:
                L = int(m.group("layer"))
                if L not in renumber:
                    raise RuntimeError(f"{key}: layer {L} carries MoE keys but has no survivors")
                if m.group("expert") is not None:
                    old = int(m.group("expert"))
                    if old not in renumber[L]:
                        continue
                    key = f"{m.group('prefix')}.experts.{renumber[L][old]}.{m.group('rest')}"
                else:
                    shape[0] = len(renumber[L])
            want[key] = (meta["dtype"], tuple(shape))
    return want


def verify_saved_layout(src, dst, survivors):
    """Header-only check of a saved pruned checkpoint against its source: every
    tensor of `expected_pruned_layout` must be in `dst` under the same name
    with the same shape. Raises otherwise — a save that renames, drops or
    reshapes a source tensor is not a prune of it, and the model class would
    fill the gap with a random initialisation on the next load, with only a
    warning. Returns {"tensors", "added", "dtype_changes"}: names only the save
    has, and dtype differences (reported, not fatal — e.g. Nemotron-H's
    `e_score_correction_bias`, which the class pins to float32)."""
    want = expected_pruned_layout(src, survivors)
    got = {}
    for shard in _shard_names(dst):
        for key, meta in _shard_header(os.path.join(dst, shard)).items():
            got[key] = (meta["dtype"], tuple(meta["shape"]))
    lost = sorted(set(want) - set(got))
    reshaped = sorted(k for k in want.keys() & got.keys() if want[k][1] != got[k][1])
    if lost or reshaped:
        parts = []
        if lost:
            parts.append(f"{len(lost)} source tensors are missing (e.g. {lost[0]})")
        if reshaped:
            k = reshaped[0]
            parts.append(f"{len(reshaped)} have another shape (e.g. {k}: {list(got[k][1])}, expected {list(want[k][1])})")
        raise RuntimeError(f"{dst} is not a prune of {src}: " + "; ".join(parts))
    return {"tensors": len(got), "added": sorted(set(got) - set(want)),
            "dtype_changes": {k: [want[k][0], got[k][0]] for k in sorted(want) if want[k][0] != got[k][0]}}


def _checkpoint_bytes(path):
    if not os.path.isdir(path):
        return None
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors"))


def _check_loading_info(info, allow_missing=False):
    """Refuse a load that did not take the model's weights from the checkpoint.
    transformers only warns when checkpoint keys and the class layout disagree
    and initialises what is missing at random: the observation pass would then
    rank noise, and the reload save would write it.

    An MoE key among the missing / unexpected / mismatched keys is always
    fatal — bar an unexpected key of a side stack (`_SIDE_STACKS`), a block no
    class of the model's own stack is meant to take. Any other weight the
    checkpoint did not supply is fatal unless `allow_missing` (a class can add
    a buffer its checkpoints predate). Checkpoint tensors the class does not
    use are reported only: nothing was initialised for them, the stream save
    stage copies them, and a reload save that drops them fails
    `verify_saved_layout`."""
    keys = {field: sorted(k if isinstance(k, str) else k[0] for k in info.get(field) or ())
            for field in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    moe = {field: [k for k in ks if _match_moe_key(k) and not (field == "unexpected_keys" and _side_stack(k))]
           for field, ks in keys.items()}
    if any(moe.values()):
        raise RuntimeError("MoE weights did not load from the checkpoint as stored ("
                           + "; ".join(f"{field}: {len(ks)}, e.g. {ks[0]}" for field, ks in moe.items() if ks)
                           + ") — refusing to observe or save randomly initialised experts")
    fresh = keys["missing_keys"] + keys["mismatched_keys"]
    if fresh:
        what = (f"{len(fresh)} weights were not taken from the checkpoint and are randomly initialised "
                f"(e.g. {', '.join(fresh[:4])})")
        if not allow_missing:
            raise RuntimeError(f"{what} — refusing to observe or save them; if they are buffers the checkpoint "
                               f"predates, --allow-missing-keys accepts them")
        print(f"  WARN: {what}; accepted (--allow-missing-keys)")
    if keys["unexpected_keys"]:
        print(f"  note: {len(keys['unexpected_keys'])} checkpoint tensors are not used by the model class "
              f"(e.g. {keys['unexpected_keys'][0]}); the stream save stage keeps them")


def _gate_num_experts(mod):
    """Return the expert count of an MoE router/gate module, or None if `mod`
    isn't one. Handles the plain `nn.Linear` gate (Qwen3Moe), custom routers
    like `Qwen3_5MoeTopKRouter` / `NemotronHTopkRouter` (a raw `weight
    [num_experts, hidden]` Parameter) and `Gemma4TextRouter` (a `proj` Linear)."""
    if isinstance(mod, torch.nn.Linear):
        return mod.out_features
    for attr in ("num_experts", "n_routed_experts"):
        ne = getattr(mod, attr, None)
        if ne is not None:
            return int(ne)
    w = getattr(mod, "weight", None)
    if w is not None and w.dim() == 2:
        return int(w.shape[0])
    proj = getattr(mod, "proj", None)
    if isinstance(proj, torch.nn.Linear):
        return proj.out_features
    return None


@dataclass
class MoEBlock:
    """One prunable MoE block of a loaded model."""
    layer: int                  # index in `.layers`
    name: str                   # path of `owner`
    owner: torch.nn.Module      # owns router + experts: `.mlp` (Qwen), the decoder layer (Gemma 4), `.mixer` (Nemotron-H)
    router: torch.nn.Module     # `owner.gate` or `owner.router`
    experts: torch.nn.Module
    fused: bool                 # experts = one module of [num_experts, ...] stacks, vs a ModuleList of experts
    num_experts: int


_OWNER_NAME = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.[^.]+)?$")


def discover_moe_blocks(model: torch.nn.Module) -> dict[int, MoEBlock]:
    """{layer_idx: MoEBlock} for every MoE block of the model.

    Path-agnostic and layout-agnostic: a block is a `.layers.<L>` module, or a
    direct child of one, that owns a router (`gate` or `router`) and `experts`
    — `layers.<L>.mlp` on Qwen3Moe / Qwen3_5Moe (however deep the language
    model is nested), the decoder layer itself on Gemma 4 (whose `mlp` child is
    the dense half and owns neither), `layers.<L>.mixer` on the MoE layers of a
    Nemotron-H hybrid (its Mamba2 and attention mixers own neither, so they are
    skipped). Raises rather than guess on a router or experts it cannot size."""
    blocks: dict[int, MoEBlock] = {}
    for name, mod in model.named_modules():
        m = _OWNER_NAME.search(name)
        if not m:
            continue
        router = getattr(mod, "gate", None)
        if not isinstance(router, torch.nn.Module):
            router = getattr(mod, "router", None)
        experts = getattr(mod, "experts", None)
        if not (isinstance(router, torch.nn.Module) and isinstance(experts, torch.nn.Module)):
            continue
        layer = int(m.group(1))
        if isinstance(experts, torch.nn.ModuleList):
            fused, n_exp = False, len(experts)
        else:
            stacks = [p for _, p in experts.named_parameters(recurse=False)]
            if not stacks or any(p.dim() < 2 for p in stacks) or len({p.shape[0] for p in stacks}) != 1:
                raise RuntimeError(f"{name}.experts ({type(experts).__name__}) is neither a ModuleList of experts "
                                   f"nor fused [num_experts, ...] stacks")
            fused, n_exp = True, int(stacks[0].shape[0])
        if _gate_num_experts(router) != n_exp:
            raise RuntimeError(f"{name}: router {type(router).__name__} sizes to {_gate_num_experts(router)} "
                               f"experts, experts hold {n_exp}")
        if layer in blocks:
            raise RuntimeError(f"two MoE blocks claim layer {layer}: {blocks[layer].name} and {name}")
        blocks[layer] = MoEBlock(layer, name, mod, router, experts, fused, n_exp)
    return blocks


class REAPSaliencyTracker:
    """Observe every MoE block; accumulate per-expert saliency.

    The saliency formula is a simplification of the Cerebras paper:
        S_{L,E} = sum_t (gate_t_E * ||expert_E(x_t)||_2)
    where the sum is over calibration tokens that the router sent to expert E
    (i.e., E was in the top-k for token t). `gate` is the weight the block
    multiplies the expert output by (on Gemma 4 that includes
    `per_expert_scale`), taken in absolute value.

    Three observers, by in-memory layout:
      * fused stacks (Gemma 4, native Nemotron-H): the experts module's forward
        `(hidden_states, top_k_index, top_k_weights)` is wrapped. The stock
        result is returned untouched; a second pass through the same stock
        forward, one row per (token, slot) with weight 1, gives every routed
        expert's raw output, so the sum above is exact per token.
      * a per-expert ModuleList whose owner has `route_tokens_to_experts`
        (Nemotron-H remote code): that method is wrapped to capture the routing
        and each expert module gets a forward hook; rows are paired with their
        tokens by checking the expert's input rows against the block's.
      * any other per-expert ModuleList (the Qwen unfuse helpers): forward
        hooks on the router and each `experts.<i>.down_proj`, pairing the
        batch-mean gate with the summed norms (the shipped Coder-30B path).

    Offload-safe: accelerate keeps the original forward of a dispatched module
    in `_old_forward` and calls it between loading and offloading the weights,
    so that is what gets wrapped when present.

    We accumulate per-expert across the full calibration corpus, then
    `survivors_per_layer` returns the layer-wise pruned set.
    """

    def __init__(self, model: torch.nn.Module, top_k: int, verbose: bool = True):
        self.top_k = top_k
        self.verbose = verbose
        # layer_idx -> tensor[num_experts] (float64 for accumulation precision)
        self.saliency: dict[int, torch.Tensor] = {}
        # layer_idx -> tensor[num_experts] (int64): tokens routed to each expert
        self.routed_tokens: dict[int, torch.Tensor] = {}
        # transient, per layer: the routing of the forward in flight
        self._routing_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._expert_inputs: dict[int, torch.Tensor] = {}
        self.hooks: list = []
        self._unwrap: list = []
        self._install(model)

    def _install(self, model: torch.nn.Module):
        n = {"fused": 0, "routed": 0, "hooked": 0}
        for layer_idx, blk in sorted(discover_moe_blocks(model).items()):
            self.saliency[layer_idx] = torch.zeros(blk.num_experts, dtype=torch.float64)
            self.routed_tokens[layer_idx] = torch.zeros(blk.num_experts, dtype=torch.int64)
            if blk.fused:
                self._observe_fused(layer_idx, blk.experts)
                n["fused"] += 1
            elif callable(getattr(blk.owner, "route_tokens_to_experts", None)):
                self._observe_routed(layer_idx, blk)
                n["routed"] += 1
            else:
                self._observe_hooked(layer_idx, blk)
                n["hooked"] += 1
        if self.verbose:
            print(f"[REAPSaliencyTracker] observing {len(self.saliency)} MoE layers: {n['fused']} fused-stack, "
                  f"{n['routed']} per-expert with captured routing, {n['hooked']} per-expert down_proj-hooked")

    def _wrap(self, module, attr, fn):
        """Shadow `module.<attr>` with `fn` on the instance; undone by remove()."""
        had = attr in vars(module)
        prev = vars(module).get(attr)
        setattr(module, attr, fn)

        def undo():
            if had:
                setattr(module, attr, prev)
            else:
                delattr(module, attr)
        self._unwrap.append(undo)

    # ---- fused stacks -----------------------------------------------------
    def _observe_fused(self, layer_idx: int, experts: torch.nn.Module):
        attr = "_old_forward" if hasattr(experts, "_old_forward") else "forward"
        stock = getattr(experts, attr)

        def forward_and_record(hidden_states, top_k_index, top_k_weights, *args, **kwargs):
            out = stock(hidden_states, top_k_index, top_k_weights, *args, **kwargs)
            with torch.no_grad():
                k = top_k_index.shape[-1]
                # every (token, slot) pair as its own row, weight 1 → raw expert outputs
                tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
                raw = stock(tokens.repeat_interleave(k, dim=0), top_k_index.reshape(-1, 1),
                            torch.ones_like(top_k_weights).reshape(-1, 1), *args, **kwargs)
                contrib = top_k_weights.reshape(-1).float().abs() * raw.float().norm(dim=-1)
                idx = top_k_index.reshape(-1).cpu()
                self.saliency[layer_idx].index_add_(0, idx, contrib.double().cpu())
                self.routed_tokens[layer_idx].index_add_(0, idx, torch.ones_like(idx))
            return out

        self._wrap(experts, attr, forward_and_record)

    # ---- per-expert modules, routing captured from the owner ---------------
    def _observe_routed(self, layer_idx: int, blk: MoEBlock):
        owner = blk.owner
        route = owner.route_tokens_to_experts

        def route_and_record(*args, **kwargs):
            idx, weights = route(*args, **kwargs)
            self._routing_cache[layer_idx] = (idx.detach(), weights.detach())
            return idx, weights

        self._wrap(owner, "route_tokens_to_experts", route_and_record)
        # The matrix the experts' input rows are gathered from: the output of the
        # latent projection (an Identity without `moe_latent_size`), else the block input.
        latent = getattr(owner, "fc1_latent_proj", None)
        if isinstance(latent, torch.nn.Module):
            self.hooks.append(latent.register_forward_hook(
                lambda mod, inp, out: self._expert_inputs.__setitem__(layer_idx, out.detach())))
        else:
            self.hooks.append(owner.register_forward_pre_hook(
                lambda mod, inp: self._expert_inputs.__setitem__(layer_idx, inp[0].detach())))
        for expert_idx, expert in enumerate(blk.experts):
            self.hooks.append(expert.register_forward_hook(self._make_routed_expert_hook(layer_idx, expert_idx)))

    def _make_routed_expert_hook(self, layer_idx: int, expert_idx: int):
        def hook(module, inp, out):
            routing = self._routing_cache.get(layer_idx)
            if routing is None or out.numel() == 0:
                return
            with torch.no_grad():
                idx, weights = routing
                rows = inp[0]
                block_in = self._expert_inputs[layer_idx].reshape(-1, rows.shape[-1])
                picked = idx == expert_idx                          # [tokens, top_k]
                # The block gathers this expert's tokens slot-major (torch.where on the
                # [top_k, tokens] mask); accept token-major too, and nothing unverified.
                for slot, tok in (torch.where(picked.t()), torch.where(picked)[::-1]):
                    if tok.numel() == rows.shape[0] and torch.equal(block_in[tok], rows):
                        break
                else:
                    raise RuntimeError(f"layer {layer_idx} expert {expert_idx}: cannot pair the expert's "
                                       f"{rows.shape[0]} input rows with the tokens routed to it")
                gates = weights[tok, slot].float().abs()
                norms = out.detach().float().norm(dim=-1)
                self.saliency[layer_idx][expert_idx] += float((gates * norms).sum())
                self.routed_tokens[layer_idx][expert_idx] += int(tok.numel())
        return hook

    # ---- per-expert modules, router + down_proj hooks (Qwen unfuse helpers) -
    def _observe_hooked(self, layer_idx: int, blk: MoEBlock):
        self.hooks.append(blk.router.register_forward_hook(self._make_router_hook(layer_idx)))
        for expert_idx, expert in enumerate(blk.experts):
            down = getattr(expert, "down_proj", None)
            if not isinstance(down, torch.nn.Linear):
                raise RuntimeError(f"{blk.name}.experts.{expert_idx} ({type(expert).__name__}) has no `down_proj` "
                                   f"Linear to observe")
            self.hooks.append(down.register_forward_hook(self._make_expert_hook(layer_idx, expert_idx)))

    def _make_router_hook(self, layer_idx: int):
        def hook(module, inp, out):
            with torch.no_grad():
                if isinstance(out, (tuple, list)):
                    # Qwen3_5MoeTopKRouter: (router_logits, router_scores, router_indices)
                    # — already top-k'd; use the scores/indices directly.
                    topk_probs = out[1].detach().float()
                    topk_idx = out[2].detach()
                    if topk_probs.dim() > 2:
                        topk_probs = topk_probs.reshape(-1, topk_probs.shape[-1])
                        topk_idx = topk_idx.reshape(-1, topk_idx.shape[-1])
                else:
                    # Plain nn.Linear gate (Qwen3Moe): raw logits over all experts.
                    logits = out.detach().float()
                    if logits.dim() > 2:
                        logits = logits.reshape(-1, logits.shape[-1])  # flatten batch + seq
                    probs = logits.softmax(dim=-1)
                    topk_probs, topk_idx = probs.topk(self.top_k, dim=-1)
                # Cache on CPU so expert hooks can read it without GPU sync overhead per call
                self._routing_cache[layer_idx] = (topk_probs.cpu(), topk_idx.cpu())
        return hook

    def _make_expert_hook(self, layer_idx: int, expert_idx: int):
        def hook(module, inp, out):
            with torch.no_grad():
                # out: [num_tokens_routed_to_this_expert, hidden_size]
                if out.numel() == 0:
                    return
                # Per-routed-token L2 norm of the expert's output
                output_norms = out.detach().float().norm(dim=-1)  # [num_routed]
                num_routed = output_norms.numel()
                if num_routed == 0:
                    return
                # Lookup average routing prob this expert received in the current batch
                # (we don't have token-by-token alignment between the gate hook's flat
                # output and the expert's filtered token batch, so we use the mean
                # routing prob for this expert as an approximation; sum_t gate_t * norm
                # collapses to mean(gate) * sum(norm) under that approximation, which
                # matches Cerebras's gating-weighted formula in expectation).
                cache = self._routing_cache.get(layer_idx)
                if cache is None:
                    weight = 1.0
                else:
                    topk_probs, topk_idx = cache
                    # mask of (token, k) positions where this expert was selected
                    mask = (topk_idx == expert_idx)
                    if mask.any():
                        weight = topk_probs[mask].mean().item()
                    else:
                        weight = 0.0
                contribution = float(weight) * float(output_norms.sum().item())
                self.saliency[layer_idx][expert_idx] += contribution
                self.routed_tokens[layer_idx][expert_idx] += num_routed
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        for undo in reversed(self._unwrap):
            undo()
        self._unwrap.clear()
        self._routing_cache.clear()
        self._expert_inputs.clear()

    def survivors_per_layer(self, k: int) -> dict[int, list[int]]:
        """For each MoE layer return the top-k expert indices (sorted ascending)."""
        out = {}
        for L in sorted(self.saliency):
            sal = self.saliency[L]
            top = sal.topk(min(k, sal.numel())).indices.tolist()
            out[L] = sorted(top)
        return out


# Router tensors, named relative to the router module, that carry one row or
# entry per expert — and the ones that do not. A router tensor in neither set is
# refused: telling them apart by shape breaks when hidden_size == num_experts.
_ROUTER_PER_EXPERT = ("weight", "bias", "e_score_correction_bias", "proj.weight", "per_expert_scale")
_ROUTER_SHARED = ("scale",)


def _slice_rows(holder, leaf, tensor, keep_t):
    new = tensor.detach().index_select(0, keep_t.to(tensor.device)).clone()
    if isinstance(tensor, torch.nn.Parameter):
        new = torch.nn.Parameter(new, requires_grad=tensor.requires_grad)
    setattr(holder, leaf, new)  # a registered buffer stays a buffer


def _slice_router(name, router, keep_t, num_experts):
    """Slice every per-expert tensor of a custom router to `keep_t`, in place."""
    sliced = []
    for tname, t in list(router.named_parameters()) + list(router.named_buffers()):
        if tname in _ROUTER_SHARED:
            continue
        if tname not in _ROUTER_PER_EXPERT:
            raise RuntimeError(f"{name}: router tensor `{tname}` {tuple(t.shape)} is not a known per-expert or "
                               f"shared tensor — refusing to guess")
        if t.shape[0] != num_experts:
            raise RuntimeError(f"{name}: router tensor `{tname}` has {t.shape[0]} rows for {num_experts} experts")
        path, _, leaf = tname.rpartition(".")
        holder = router.get_submodule(path) if path else router
        _slice_rows(holder, leaf, t, keep_t)
        if isinstance(holder, torch.nn.Linear) and leaf == "weight":
            holder.out_features = len(keep_t)
        sliced.append(tname)
    if not {"weight", "proj.weight"} & set(sliced):
        raise RuntimeError(f"{name}: router {type(router).__name__} has no projection weight to slice")


def _slice_stacks(name, experts, keep_t, num_experts):
    """Slice every fused [num_experts, ...] stack of an experts module, in place."""
    tensors = list(experts.named_parameters()) + list(experts.named_buffers())
    for tname, t in tensors:
        if "." in tname or t.dim() < 1 or t.shape[0] != num_experts:
            raise RuntimeError(f"{name}.experts: `{tname}` {tuple(t.shape)} is not a [num_experts, ...] stack")
        _slice_rows(experts, tname, t, keep_t)


def prune_model(model: torch.nn.Module, survivors_per_layer: dict[int, list[int]]) -> None:
    """In-place: drop pruned experts and slice the router's per-expert tensors to the surviving set.

    The model's MoE layers must be exactly the layers in `survivors_per_layer`
    (a layer left unpruned would sit under a pruned config). Flavors:
      * Qwen3Moe — `mlp.gate` is an `nn.Linear [num_experts, hidden]`; replace it
        with a sliced Linear and rebuild experts as a plain ModuleList (the
        original, proven Coder-30B-A3B-REAP path, unchanged).
      * Qwen3_5Moe — `mlp.gate` is a `Qwen3_5MoeTopKRouter` (raw `weight`
        Parameter + `num_experts`); slice the Parameter in place and prune the
        experts by in-place deletion so the `Qwen3_5MoeExpertsUnfused` instance
        (and its fuse-on-save hook) survives → the pruned model saves as a
        standard fused Qwen3_5Moe checkpoint.
      * Gemma 4 — `router.proj.weight` and `router.per_expert_scale` rows, and the
        fused `experts.gate_up_proj` / `.down_proj` stacks, sliced in place. The
        dense `mlp` of the same layer and `router.scale` are not touched.
      * Nemotron-H — `mixer.gate.weight` and the `e_score_correction_bias` buffer
        rows; the fused `experts.up_proj` / `.down_proj` stacks (native class) or
        the per-expert ModuleList (remote code) in place. `shared_experts` and
        the Mamba2 / attention layers are not touched.
    Every cached expert count on the block (`num_experts`, `n_routed_experts`,
    a sliced Linear's `out_features`) follows.
    """
    blocks = discover_moe_blocks(model)
    missing = sorted(set(survivors_per_layer) - set(blocks))
    if missing:
        raise RuntimeError(
            f"no MoE block found for layers {missing[:5]}... "
            f"(found {len(blocks)} MoE layers; survivors expects {len(survivors_per_layer)})"
        )
    unpruned = sorted(set(blocks) - set(survivors_per_layer))
    if unpruned:
        raise RuntimeError(f"MoE layers {unpruned[:5]}... have no survivors — refusing to leave them "
                           f"unpruned under a pruned config")
    counts = sorted({blk.num_experts for blk in blocks.values()})
    if len(counts) != 1:
        raise RuntimeError(f"MoE layers hold {counts} experts — one count per model is required")
    _check_survivors(survivors_per_layer, counts[0])
    for layer_idx, keep in survivors_per_layer.items():
        blk = blocks[layer_idx]
        layer_mlp, gate = blk.owner, blk.router
        if isinstance(gate, torch.nn.Linear) and not blk.fused:
            keep_t = torch.tensor(keep, dtype=torch.long, device=gate.weight.device)
            new_gate = torch.nn.Linear(gate.in_features, len(keep), bias=(gate.bias is not None),
                                       device=gate.weight.device, dtype=gate.weight.dtype)
            with torch.no_grad():
                new_gate.weight.copy_(gate.weight.index_select(0, keep_t))
                if gate.bias is not None:
                    new_gate.bias.copy_(gate.bias.index_select(0, keep_t))
            layer_mlp.gate = new_gate
            old_experts = layer_mlp.experts
            layer_mlp.experts = torch.nn.ModuleList([old_experts[i] for i in keep])
            continue
        keep_t = torch.tensor(keep, dtype=torch.long)
        _slice_router(blk.name, gate, keep_t, blk.num_experts)
        experts = blk.experts
        if blk.fused:
            _slice_stacks(blk.name, experts, keep_t, blk.num_experts)
        else:
            # Prune experts IN PLACE (preserve the ModuleList instance + its hooks).
            keep_set = set(keep)
            for i in reversed(range(len(experts))):
                if i not in keep_set:
                    del experts[i]
        for mod in (layer_mlp, gate, experts):
            for attr in ("num_experts", "n_routed_experts"):
                if isinstance(getattr(mod, attr, None), int):
                    setattr(mod, attr, len(keep))


def _fmt_layers(layers):
    layers = sorted(layers)
    if layers and layers == list(range(layers[0], layers[-1] + 1)):
        return f"{layers[0]}-{layers[-1]}"
    return str(layers)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path or HF id of BF16 base model")
    p.add_argument("--save-path", required=True, help="Output dir for pruned BF16")
    p.add_argument("--keep-experts", type=int, default=96, help="Experts to KEEP per layer")
    p.add_argument("--dataset", default="theblackcat102/evol-codealpaca-v1")
    p.add_argument("--text-field", default=None,
                   help="Field name in the dataset for the prompt text. Default = auto-detect.")
    p.add_argument("--num-samples", type=int, default=1024)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--pack-to", type=int, default=0, metavar="TOKENS",
                   help="Concatenate the tokenized samples (EOS between them) into sequences of this many "
                        "tokens and run one forward per sequence instead of one per sample. With CPU "
                        "offload most of a forward is moving weights to the GPU, so this divides the "
                        "observation time by about TOKENS / sample length. Same tokens, same routing "
                        "statistics, except that a sample can attend to the ones before it. 0 = off.")
    p.add_argument("--max-memory-per-gpu", default="20GiB",
                   help="Per-GPU max memory for accelerate device_map (24GB 3090s: ~20GiB; "
                        "32GB R9700s: pass 28GiB)")
    p.add_argument("--max-memory-cpu", default="auto",
                   help="CPU offload cap for accelerate device_map. 'auto' = host RAM minus a "
                        "14 GiB headroom (this 62 GB box → ~48GiB). A fixed >RAM value OOMs the box.")
    p.add_argument("--attn-implementation", default=None,
                   help="Passed to from_pretrained when set. A Nemotron-H remote-code config asks for "
                        "flash_attention_2: pass `eager` (or `sdpa`) where flash-attn is not installed.")
    p.add_argument("--whole-model", action="store_true",
                   help="Load the wrapper class of a checkpoint whose language model can be loaded alone "
                        "(Nemotron-3-Nano-Omni: needs the vision tower's remote code and packages). "
                        "Default: the language model alone, through transformers' own class.")
    p.add_argument("--save-mode", choices=("auto", "reload", "stream"), default="auto",
                   help="reload = CPU reload + save_pretrained (needs RAM > checkpoint); "
                        "stream = slice the safetensors shards directly (RAM ≈ one shard); "
                        "auto = stream when the checkpoint exceeds host RAM minus 14 GiB, ships its "
                        "own model code (auto_map; reload is refused) or carries an MTP head (mtp.*, "
                        "which a reload save drops).")
    p.add_argument("--allow-missing-keys", action="store_true",
                   help="Accept non-MoE weights that the checkpoint does not supply and the model class "
                        "initialises itself. Default: such a load is refused.")
    p.add_argument("--survivors-from", default=None,
                   help="reap_report.json from an earlier run: skip the observation pass and "
                        "go straight to the save stage with its survivors.")
    p.add_argument("--preflight", action="store_true",
                   help="CPU-only check, no weights loaded: config → loader class + expert counts + the "
                        "layers that must be MoE, shard key layout for the stream stage. Exit 0 = ready.")
    args = p.parse_args()

    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    print(f"Model:    {args.model}")
    print(f"Save:     {args.save_path}")
    print(f"Keep:     {args.keep_experts} experts per layer")
    print(f"Dataset:  {args.dataset} ({args.num_samples} samples × {args.max_length} tokens)")
    print(f"RAM:      {ram_gb:.1f} GB")

    # Config-only preflight: fail before the multi-ten-GB load, not after it.
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model_cls = pick_model_class(config)
    load_kwargs = {"trust_remote_code": True}
    loads = model_cls.__name__
    lm_only = None if args.whole_model else language_model_loader(
        config, args.model if os.path.isdir(args.model) else None)
    if lm_only:
        model_cls, lm_config, key_mapping = lm_only
        load_kwargs = {"config": lm_config, "key_mapping": key_mapping}
        loads = (f"{model_cls.__name__} on llm_config alone (transformers' own {lm_config.model_type} class, the "
                 f"{_WRAPPED_LM}.* tensors; the wrapper class and its towers are not loaded)")
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    num_experts, top_k = read_expert_counts(config)
    print(f"Config:   {type(config).__name__} → {loads}; num_experts={num_experts}, top_k={top_k}")
    if args.keep_experts >= num_experts:
        raise ValueError(f"--keep-experts {args.keep_experts} ≥ num_experts {num_experts}; nothing to prune")
    if args.keep_experts < top_k:
        raise ValueError(f"--keep-experts {args.keep_experts} < top_k {top_k}; every token routes to top_k experts")
    text_cfg = _text_config(config)
    n_group = getattr(text_cfg, "n_group", None)
    if n_group not in (None, 1):
        raise ValueError(f"n_group={n_group}: grouped routing splits the experts into equal contiguous groups, "
                         f"which a per-layer top-k prune does not preserve — not supported")
    expected = expected_moe_layers(config)
    quant = getattr(config, "quantization_config", None)
    quant_method = (quant.get("quant_method") if isinstance(quant, dict) else getattr(quant, "quant_method", None)
                    ) if quant else None

    save_mode = args.save_mode
    ckpt_bytes = _checkpoint_bytes(args.model)
    remote_code = uses_remote_code(config)
    side_keys = side_stack_keys(args.model) if ckpt_bytes is not None else []
    side_names = "/".join(sorted({_side_stack(k) for k in side_keys}))
    if save_mode == "reload" and remote_code:
        raise ValueError("--save-mode reload is not supported for a checkpoint that ships its own model code "
                         "(config auto_map): save_pretrained does not write it back as it was read — it re-keys "
                         "the weights through transformers' built-in mapping for the same model_type and leaves "
                         "the checkpoint's Python files behind. Use --save-mode stream")
    if save_mode == "auto":
        fits = ckpt_bytes is None or ckpt_bytes / 1024**3 < ram_gb - 14
        save_mode = "reload" if fits and not remote_code and not side_keys else "stream"
    if save_mode == "stream" and ckpt_bytes is None:
        raise ValueError("--save-mode stream needs a local checkpoint directory")
    ckpt_gb = "n/a" if ckpt_bytes is None else f"{ckpt_bytes / 1024**3:.1f} GiB"
    print(f"Save mode: {save_mode} (checkpoint {ckpt_gb}{'; remote code' if remote_code else ''}"
          f"{f'; {len(side_keys)} {side_names}.* tensors' if side_keys else ''})")
    if side_keys and save_mode == "reload":
        print(f"  WARN: the checkpoint holds {len(side_keys)} {side_names}.* tensors. A model class that does not "
              f"load them (transformers' Qwen3.5 classes) saves without them, and that save fails its header "
              f"check; --save-mode stream keeps them")

    if args.preflight:
        if ckpt_bytes is None:
            raise ValueError("--preflight needs a local checkpoint directory")
        layers = scan_checkpoint_layout(args.model, num_experts)
        bad = sorted(L for L, c in layers.items() if not (c["gate"] and c["experts"]))
        owners = sorted({re.sub(r"\.layers\.\d+", ".layers.<L>", c["owner"]) for c in layers.values()})
        kinds = sorted({"fused expert stacks" if c["fused"] else "per-expert keys"
                        for c in layers.values() if c["fused"] is not None})
        print(f"Layout:   {len(layers)} MoE layers with router + expert keys"
              + (f" ({' + '.join(kinds)} under {', '.join(owners)}; layers {_fmt_layers(layers)})" if layers else "")
              + (f"; INCOMPLETE layers {bad[:8]}" if bad else ""))
        if side_keys:
            side = {owner: L for L, c in sorted(layers.items()) for owner in c["side"]}
            print(f"Side:     {len(side_keys)} {side_names}.* tensors beside the layer stack (transformers' Qwen3.5 "
                  f"classes do not load them: never observed, and lost by a reload save)"
                  + "".join(f"; MoE block {owner} — the stream stage cuts it with the survivors of layer {L}"
                            for owner, L in side.items()))
        n_cfg = getattr(text_cfg, "num_hidden_layers", None)
        types = getattr(text_cfg, "layers_block_type", None)
        mix = (", ".join(f"{types.count(t)} {t}" for t in sorted(set(types))) if types else "every layer")
        match = bool(layers) if expected is None else sorted(layers) == expected
        print(f"Expected: {'unknown' if expected is None else len(expected)} MoE layers of {n_cfg} per the config "
              f"({mix}) — {'match' if match else 'MISMATCH: config says ' + _fmt_layers(expected or [])}")
        if quant:
            print(f"Quantized: quantization_config ({quant_method}) — not a BF16 base: the observation pass "
                  f"cannot load it; this run only checked the key layout")
        ok = bool(layers) and not bad and match and not quant
        print(f"Preflight: {'OK' if ok else 'FAIL'} (config num_hidden_layers={n_cfg})")
        sys.exit(0 if ok else 1)

    if quant:
        raise ValueError(f"{args.model} is a quantized checkpoint (quantization_config: {quant_method}); "
                         f"REAP observes and prunes the BF16 base")

    report = {
        "args": vars(args),
        "original_num_experts": num_experts,
        "kept_experts_per_layer": args.keep_experts,
        "save_mode": save_mode,
        "loader": loads,
    }

    if args.survivors_from:
        survivors, prior = load_survivors(args.survivors_from)
        report["saliency_per_layer"] = prior.get("saliency_per_layer", {})
        report["routed_tokens_per_layer"] = prior.get("routed_tokens_per_layer", {})
        report["survivors_from"] = os.path.abspath(args.survivors_from)
        bad = sorted(L for L, keep in survivors.items() if len(keep) != args.keep_experts)
        if bad:
            raise ValueError(f"{args.survivors_from}: layers {bad[:5]} keep ≠ --keep-experts {args.keep_experts}")
        if expected is not None and sorted(survivors) != expected:
            raise ValueError(f"{args.survivors_from}: survivors cover layers {_fmt_layers(survivors)}, the config "
                             f"has MoE layers {_fmt_layers(expected)}")
        if save_mode == "reload":
            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        print(f"\n[1-4/4] Survivors for {len(survivors)} layers read from {args.survivors_from}; observation skipped")
    else:
        # Build max_memory dict for accelerate. CPU cap must stay under host RAM —
        # the original R9700 hardcode of 100GiB OOMs this 62 GB box (and any host
        # where the BF16 base + activations exceed RAM during offload).
        cpu_cap = args.max_memory_cpu
        if cpu_cap == "auto":
            cpu_cap = f"{max(8, int(ram_gb) - 14)}GiB"
        n_visible = torch.cuda.device_count()
        max_memory = {i: args.max_memory_per_gpu for i in range(n_visible)}
        max_memory["cpu"] = cpu_cap
        print(f"max_memory: {max_memory} (n_visible_gpus={n_visible})")

        print("\n[1/4] Loading tokenizer + model on multi-GPU...")
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model, loading_info = model_cls.from_pretrained(
            args.model,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            max_memory=max_memory,
            output_loading_info=True,
            **load_kwargs,
        )
        _check_loading_info(loading_info, args.allow_missing_keys)
        model.eval()
        print(f"  loaded in {time.time()-t0:.0f}s ({type(model).__name__})")

        print("\n[2/4] Installing REAPSaliencyTracker hooks...")
        tracker = REAPSaliencyTracker(model, top_k=top_k)
        if not tracker.saliency:
            raise RuntimeError("no MoE block found (a `.layers.<L>` module owning a router and experts) — "
                               "nothing to observe")
        if expected is not None and sorted(tracker.saliency) != expected:
            raise RuntimeError(f"observing MoE layers {_fmt_layers(tracker.saliency)}, the config has "
                               f"{_fmt_layers(expected)} — refusing to prune a partly observed model")
        fwd = text_forward_module(model)
        if fwd is not model:
            print(f"  text-only forward goes through {type(fwd).__name__} "
                  f"({type(model).__name__}.forward needs image inputs)")
        device = _input_device(fwd)

        print(f"\n[3/4] Loading {args.dataset} + running observation pass...")
        from datasets import load_dataset
        ds = load_dataset(args.dataset, split=f"train[:{args.num_samples}]")
        print(f"  loaded {len(ds)} samples; columns: {ds.column_names[:6]}")

        # Auto-detect text field
        text_field = args.text_field
        if text_field is None:
            for cand in ("text", "instruction", "prompt", "content", "input", "messages"):
                if cand in ds.column_names:
                    text_field = cand
                    break
        if text_field is None:
            text_field = ds.column_names[0]
        print(f"  using text-field: {text_field!r}")

        t0 = time.time()
        n_processed = n_failed = 0
        if args.pack_to:
            # One forward per packed sequence; see --pack-to.
            eos = tokenizer.eos_token_id
            stream, n_samples = [], 0
            for sample in ds:
                text = sample.get(text_field) or ""
                if "output" in sample and sample.get("output"):
                    text = f"{text}\n{sample['output']}"
                if not isinstance(text, str) or not text.strip():
                    continue
                ids = tokenizer(text, max_length=args.max_length, truncation=True).input_ids
                stream.extend(ids + ([eos] if eos is not None else []))
                n_samples += 1
            seqs = [stream[j:j + args.pack_to] for j in range(0, len(stream), args.pack_to)]
            print(f"  packed {n_samples} samples, {len(stream)} tokens, into {len(seqs)} sequences of "
                  f"up to {args.pack_to} tokens")
            for k, seq in enumerate(seqs):
                ids = torch.tensor([seq], dtype=torch.long, device=device)
                try:
                    with torch.no_grad():
                        fwd(input_ids=ids, use_cache=False)
                    n_processed += 1
                except Exception as e:
                    print(f"  WARN: sequence {k} failed ({type(e).__name__}: {e})")
                    n_failed += 1
                    if n_processed == 0 and n_failed >= 2:
                        raise RuntimeError("the first 2 packed sequences both failed — lower --pack-to "
                                           "or --max-memory-per-gpu") from e
                    continue
                elapsed = time.time() - t0
                rate = (k + 1) / elapsed
                print(f"  {k+1}/{len(seqs)} sequences  ({elapsed/60:.1f}min, ETA {(len(seqs)-k-1)/rate/60:.1f}min)",
                      flush=True)
            if n_failed:
                raise RuntimeError(f"{n_failed} of {len(seqs)} packed sequences failed — refusing to prune "
                                   f"on partial statistics")
            packed_samples = n_samples
            ds = seqs  # the summary line below counts sequences
        for i, sample in enumerate(ds if not args.pack_to else []):
            text = sample.get(text_field) or ""
            # Some datasets pair instruction+output; concatenate if available
            if "output" in sample and sample.get("output"):
                text = f"{text}\n{sample['output']}"
            if not isinstance(text, str) or not text.strip():
                continue
            ids = tokenizer(text, return_tensors="pt", max_length=args.max_length,
                            truncation=True).input_ids.to(device)
            try:
                with torch.no_grad():
                    fwd(input_ids=ids, use_cache=False)
                n_processed += 1
            except Exception as e:
                print(f"  WARN: sample {i} failed ({type(e).__name__}: {e})")
                n_failed += 1
                if n_processed == 0 and n_failed >= 8:
                    raise RuntimeError("the first 8 calibration samples all failed — the model cannot run a "
                                       "text-only forward as loaded") from e
                continue
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(ds) - i - 1) / rate
                print(f"  {i+1}/{len(ds)}  ({rate:.1f} sample/s, ETA {eta/60:.1f}min)")
        elapsed = time.time() - t0
        print(f"  observation done: {n_processed}/{len(ds)} samples in {elapsed/60:.1f}min")
        if n_processed == 0:
            raise RuntimeError("every calibration sample failed — refusing to prune on zero saliency")
        dead = sorted(L for L, sal in tracker.saliency.items() if not bool((sal > 0).any()))
        if dead:
            raise RuntimeError(f"no saliency accumulated on layers {dead[:8]} — their experts were never "
                               f"observed; refusing to prune them blind")

        tracker.remove()

        print(f"\n[4/4] Computing per-layer survivors (keep top-{args.keep_experts})...")
        survivors = tracker.survivors_per_layer(args.keep_experts)
        report["saliency_per_layer"] = {str(L): tracker.saliency[L].tolist() for L in tracker.saliency}
        report["routed_tokens_per_layer"] = {str(L): tracker.routed_tokens[L].tolist() for L in tracker.routed_tokens}
        report["samples_observed"] = packed_samples if args.pack_to else n_processed
        if args.pack_to:
            report["packed"] = {"to": args.pack_to, "sequences": n_processed}
        del model, tracker, fwd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_layers = len(survivors)
    first = min(survivors)
    print(f"  {n_layers} MoE layers; example survivors layer {first}: {survivors[first][:10]}...")
    report["num_layers_pruned"] = n_layers
    report["survivors_per_layer"] = {str(L): survivors[L] for L in survivors}

    # Crash-safe: the survivors are on disk before any reload / slicing, so a
    # failed save resumes with --survivors-from instead of re-observing.
    report["stage"] = "survivors"
    path = write_report(args.save_path, report)
    print(f"  {path} written (stage=survivors; resume a failed save with --survivors-from)")

    if save_mode == "stream":
        print(f"\n[save/stream] Slicing safetensors shards {args.model} → {args.save_path} ...")
        report["stream"] = stream_prune_checkpoint(args.model, args.save_path, survivors, num_experts)
        print(f"  {report['stream']['shards']} shards, {report['stream']['tensors']} tensors, "
              f"config levels {report['stream']['config_levels_written']}")
        for owner, L in report["stream"]["side_blocks"].items():
            print(f"  WARN: {owner} was cut with the survivors of layer {L}. It is not part of the model the "
                  f"observation pass ran, so no saliency backs that choice of experts")
    else:
        # Reload the model to CPU only, then prune and save.
        # device_map="auto" with CPU offload leaves params as meta tensors after
        # dispatch, which crashes save_pretrained at safetensors._tobytes
        # (NotImplementedError: Cannot copy out of meta tensor). Loading to CPU
        # avoids the meta path entirely so save_pretrained gets real tensors.
        print("\n[save/reload] Reloading on CPU for prune + save...")
        model, loading_info = model_cls.from_pretrained(
            args.model,
            device_map=None,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            output_loading_info=True,
            **load_kwargs,
        )
        _check_loading_info(loading_info, args.allow_missing_keys)
        model.eval()

        print("\nPruning experts + slicing router weights in-place...")
        prune_model(model, survivors)
        report["config_levels_written"] = set_expert_counts(model.config, args.keep_experts)

        print(f"\nSaving pruned BF16 to {args.save_path}...")
        model.save_pretrained(args.save_path, max_shard_size="2GB")
        if ckpt_bytes is not None:
            # What save_pretrained wrote, against the source shard headers.
            try:
                check = verify_saved_layout(args.model, args.save_path, survivors)
            except RuntimeError as e:
                written = _shard_names(args.save_path)
                for name in written:
                    os.replace(os.path.join(args.save_path, name), os.path.join(args.save_path, name + ".unverified"))
                raise RuntimeError(
                    f"{e}. Its {len(written)} shards were renamed *.safetensors.unverified so the directory "
                    f"cannot load. The stream stage copies every source tensor under its own name: re-run with "
                    f"--save-mode stream --survivors-from {path}") from e
            report["reload_layout_check"] = check
            print(f"  shard headers vs source: {check['tensors']} tensors, every source tensor present with its shape"
                  + (f"; {len(check['added'])} only in the save (e.g. {check['added'][0]})" if check["added"] else "")
                  + (f"; {len(check['dtype_changes'])} changed dtype (e.g. "
                     f"{next(iter(check['dtype_changes']))}: {' → '.join(next(iter(check['dtype_changes'].values())))})"
                     if check["dtype_changes"] else ""))
        # Processor (preprocessor_config.json / video_preprocessor_config.json):
        # best effort — text-only checkpoints have none.
        try:
            from transformers import AutoProcessor
            AutoProcessor.from_pretrained(args.model, trust_remote_code=True).save_pretrained(args.save_path)
            report["processor_saved"] = True
        except Exception as e:
            report["processor_saved"] = False
            print(f"  note: no processor saved ({type(e).__name__})")

        tokenizer.save_pretrained(args.save_path)

    report["stage"] = "saved"
    write_report(args.save_path, report)
    print("  reap_report.json updated (stage=saved)")
    print("\nDone.")


if __name__ == "__main__":
    main()
