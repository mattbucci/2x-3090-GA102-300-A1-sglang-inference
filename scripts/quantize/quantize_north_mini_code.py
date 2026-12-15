#!/usr/bin/env python3
"""CohereLabs North-Mini-Code-1.0 (Cohere2MoeForCausalLM) GPTQ W4A16.

30B / 3B-active MoE: 49 layers (1 dense prefix + 48 MoE), 128 experts top-8,
sigmoid router, sliding + full attention, no shared experts. Text only, a
thinking + tool-calling code model. hidden 2048, expert intermediate 768
(768 / 128 = 6 groups, so the standard AWQ group size 128 fits).

What this recipe guards against (each cost or would have cost a full run)
-------------------------------------------------------------------------
* Experts invisible to GPTQ. transformers keeps the experts as two fused 3-D
  parameters; `targets="Linear"` then quantizes 199 of 18,631 modules.
  `patches/cohere2_moe_unfused_experts.py` registers a per-expert replacement
  that llmcompressor swaps in by itself. Before any weight is loaded, step 2
  builds the real architecture without weights, applies the same swap, runs
  llmcompressor's own module matcher and refuses to go on unless the count
  and the parameter coverage are right.
* A save that crashes after the calibration, and offloaded layers the swap
  cannot read: step 0 runs `test_cohere2_moe_unfuse.py` — a tiny model through
  the whole path, dispatched the way this run is — and stops on any failure.
* Calibration text without the model's own control tokens. This template
  renders reasoning from the message field `reasoning_content` as
  `<|START_THINKING|>…<|END_THINKING|>` and tool calls from `tool_calls` as
  `<|START_ACTION|>…`; a `<think>` inside the content is printed as plain
  text. `rows_with_structured_reasoning` moves the traces into the field, and
  step 1 counts the native token ids AFTER truncation and refuses a set that
  lacks them. (The generic `verify_thinking_preserved` looks for the literal
  `<think>` and passes exactly when the native tokens are missing.)
* Tool calls cut off. Tool rows carry their tool list and a long document in
  front of the call; at 2048 tokens 28 of 60 lost the call. Hence 4096, which
  costs 14 % more tokens.

Calibration mix, 1024 rows. GPTQ statistics are weighted by tokens, not rows,
so the mix is set by token share (step 1 prints the measured one): about a
quarter code, a third thinking traces, a quarter tool calls with results, the
rest math and chat.

Memory layout on two 24 GiB cards + 62 GiB RAM (the 57 GiB base fits neither
the cards nor a CPU-only run):

    CALIB_GPUS=0,1 CALIB_DEVICE_MAP=auto CALIB_MAX_GPU_GIB=8,20

Everything executes on GPU 0, one decoder layer at a time; GPU 1 and CPU RAM
only store weights. GPU 0 needs room for one layer's Hessians: 128 experts ×
(2 × 2048² + 768²) × 4 bytes = 4.6 GiB. They stay on the card
(`OFFLOAD_HESSIANS=0`): offloading moves each one to the CPU and back for
every sample, 19 million round trips over the run.

Usage (GPU work: never while a server or an eval is running — Rule 1):

    conda activate quant-cohere2
    CALIB_GPUS=0,1 CALIB_DEVICE_MAP=auto \\
        BASE_MODEL=<bf16 dir> OUTPUT_DIR=<ct dir> \\
        python scripts/quantize/quantize_north_mini_code.py

`SAVE_REHEARSAL=1` swaps GPTQ for data-free rounding and then saves as
usual: about a quarter of an hour on the real model, and it is the only way
to exercise step 5 at full size before a five-hour run (the save packs every
weight on the card that holds it while the unpacked copy is still there, so a
card filled to its cap during calibration runs out of memory at the save).
Its output is not a model to ship.

`DRY_DATA=1` stops after steps 0-2 (no weights loaded; CPU only, minutes).
`CALIB_ROWS_JSON=<file>` saves the rendered rows on the first run and reads
them back afterwards: three of the sources are streamed from the Hub, and a
run started at 3 a.m. should not depend on it (nor on their next revision).
A healthy run logs 384 `mlp.experts` lines for layer 1 within the first hour.

Then: `convert_moe_ct_to_awq.py <ct> <awq> --group-size 128`, and ALWAYS
`scripts/eval/check_awq_scales.py <awq> --base <bf16>` before shipping.
"""
from __future__ import annotations

import collections
import filecmp
import json
import os
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CALIB_GPUS", "")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "patches"))

import cohere2_moe_unfused_experts  # noqa: E402,F401  (import registers the per-expert calibration module)
from calibration_datasets import (  # noqa: E402
    build_calibration_dataset,
    rows_to_text,
    rows_with_structured_reasoning,
    tokenize_text_dataset,
)
from datasets import Dataset  # noqa: E402
from expert_utilization import ExpertUtilizationTracker  # noqa: E402
from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.quantization import GPTQModifier  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# Row shares. Token shares differ a lot (rows of `code_instruct` are a fifth
# the length of a thinking trace), and step 1 prints them.
RECIPE = {
    "codefeedback":           0.38,  # instruction -> prose + code, several languages
    "code_instruct":          0.10,  # short Python instruction -> code
    "am_thinking":            0.22,  # reasoning traces -> <|START_THINKING|>
    "hermes_tools_multiturn": 0.12,  # tool call -> tool result -> answer
    "numina_math":            0.08,
    "ultrachat":              0.10,  # multi-turn chat
}
# Native control tokens and the least share of rows that must still hold each
# one after truncation.
MARKERS = {
    "<|START_THINKING|>": 0.15,
    "<|END_THINKING|>": 0.15,
    "<|START_ACTION|>": 0.08,
    "<|END_ACTION|>": 0.08,
    "<|START_TOOL_RESULT|>": 0.04,
}
# Other families' inline tags. Left in the text they mean a row was not
# converted, and the model would be calibrated on them as ordinary prose.
FOREIGN = ("<think>", "</think>", "<tool_call>", "<tool_response>")
IGNORE = [
    "lm_head",
    # the router. On this architecture it is a bare parameter, not a Linear,
    # so GPTQ would not reach it anyway; kept so a refactor cannot change that
    r"re:.*mlp\.gate$",
]

BASE_MODEL = os.environ.get("BASE_MODEL", os.path.expanduser("~/AI/models/North-Mini-Code-1.0-BF16"))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.expanduser("~/AI/models"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", f"{MODELS_DIR}/North-Mini-Code-1.0-W4A16-CT")
NUM_CALIBRATION_SAMPLES = int(os.environ.get("NUM_SAMPLES", "1024"))
MAX_SEQUENCE_LENGTH = int(os.environ.get("MAX_SEQ_LEN", "4096"))
DEVICE_MAP = os.environ.get("CALIB_DEVICE_MAP", "cpu")
OFFLOAD_HESSIANS = os.environ.get("OFFLOAD_HESSIANS", "0") == "1"
ACT_DEVICE = os.environ.get("CALIB_ACT_DEVICE", "cpu")   # where activations wait between layers
PREFLIGHT = os.environ.get("PREFLIGHT", "1") == "1"
DRY_DATA = os.environ.get("DRY_DATA", "0") == "1"
SAVE_REHEARSAL = os.environ.get("SAVE_REHEARSAL", "0") == "1"
ROWS_JSON = os.environ.get("CALIB_ROWS_JSON", "")


def die(msg: str) -> None:
    print(f"\n*** ABORT: {msg}", flush=True)
    sys.exit(1)


def simulate_targets(base_model: str) -> int:
    """Which modules will GPTQ quantize? The real architecture without weights,
    the same expert swap `oneshot` will do, llmcompressor's own matcher.
    Returns the number of matched modules; aborts if it is not the whole model."""
    import torch.nn as nn
    from accelerate import init_empty_weights
    from compressed_tensors.utils import match_named_modules
    from llmcompressor.modeling.moe_context import moe_calibration_context

    config = AutoConfig.from_pretrained(base_model)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(config)
    total = sum(p.numel() for p in skeleton.parameters())
    with moe_calibration_context(skeleton, calibrate_all_experts=True):
        matched = dict(match_named_modules(skeleton, ["Linear"], IGNORE))
    import re
    shapes = collections.Counter(re.sub(r"\.\d+(?=\.|$)", ".N", n) for n in matched)
    for shape, n in sorted(shapes.items()):
        print(f"    {n:>6}  {shape}")
    covered = sum(m.weight.numel() for m in matched.values())
    left = [n for n, m in skeleton.named_modules() if isinstance(m, nn.Linear) and n not in matched]
    n_moe = sum(1 for _, m in skeleton.named_modules() if type(m).__name__ == "SequentialCohere2MoeExperts")
    n_layers = config.num_hidden_layers
    expected = 4 * n_layers + 3 * (n_layers - n_moe) + 3 * config.num_experts * n_moe
    print(f"  {len(matched)} modules to quantize, {covered / total:.1%} of {total / 1e9:.2f} B parameters; "
          f"{n_moe} MoE layers of {n_layers}; Linears left alone: {left}")
    if n_moe == 0:
        die("no MoE layer was converted to per-expert Linears — GPTQ would skip every expert")
    if len(matched) != expected:
        die(f"{len(matched)} modules matched, the architecture has {expected} "
            f"(4 attention x {n_layers} + 3 dense MLP x {n_layers - n_moe} + 3 x {config.num_experts} experts x {n_moe})")
    if covered / total < 0.9:
        die(f"only {covered / total:.1%} of the parameters would be quantized")
    if any(n.endswith("mlp.gate") or n == "lm_head" for n in matched):
        die("a router or the output head is among the targets")
    return len(matched)


ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
print(f"Model:  {BASE_MODEL}")
print(f"Output: {OUTPUT_DIR}")
print(f"RAM:    {ram_gb:.1f} GB   CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r}   device_map={DEVICE_MAP}")
print(f"Calibration: {NUM_CALIBRATION_SAMPLES} samples x up to {MAX_SEQUENCE_LENGTH} tokens")

# --- 0. Preflight: the whole path on a tiny model, dispatched like this run ---
if PREFLIGHT:
    layout = "gpu" if (DEVICE_MAP == "auto" and os.environ["CUDA_VISIBLE_DEVICES"]) else "plain"
    print(f"\n[0/5] Preflight: miniature run, layout {layout} ...", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "test_cohere2_moe_unfuse.py"), "--layout", layout],
                       capture_output=True, text=True)
    tail = [ln for ln in r.stdout.splitlines() if "FAIL" in ln or "passed" in ln]
    print("  " + "\n  ".join(tail[-12:]))
    if r.returncode != 0:
        print(r.stderr[-3000:])
        die("the miniature run failed; a real run would fail the same way, hours later")

# --- 1. Calibration set through the model's own chat template ---
print("\n[1/5] Building the calibration set ...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.chat_template is None:
    die(f"{BASE_MODEL} has no chat_template")
marker_ids = {m: tokenizer.convert_tokens_to_ids(m) for m in MARKERS}
if any(i is None or i == tokenizer.unk_token_id for i in marker_ids.values()):
    die(f"the tokenizer does not know the control tokens: {marker_ids}")

if ROWS_JSON and os.path.exists(ROWS_JSON):
    with open(ROWS_JSON) as f:
        saved = json.load(f)
    if saved.get("recipe") != RECIPE or saved.get("num_samples") != NUM_CALIBRATION_SAMPLES:
        die(f"{ROWS_JSON} was built for another recipe or sample count; remove it or point CALIB_ROWS_JSON elsewhere")
    texts, sources = saved["texts"], saved["sources"]
    print(f"Read {len(texts)} rendered rows from {ROWS_JSON}")
else:
    rows = build_calibration_dataset(recipe=RECIPE, num_samples=NUM_CALIBRATION_SAMPLES, seed=42)
    rows = [r for r in rows if any(m.get("role") == "assistant" for m in r["messages"])]
    texts, sources = [], []
    for row in rows_with_structured_reasoning(rows):
        one = rows_to_text([row], tokenizer, enable_thinking=True, drop_images=True)
        if len(one):
            texts.append(one[0]["text"])
            sources.append(row["source"])
    print(f"Rendered {len(texts)} of {NUM_CALIBRATION_SAMPLES} rows")
    if ROWS_JSON:
        with open(ROWS_JSON + ".tmp", "w") as f:
            json.dump({"recipe": RECIPE, "num_samples": NUM_CALIBRATION_SAMPLES, "seed": 42, "texts": texts, "sources": sources}, f)
        os.replace(ROWS_JSON + ".tmp", ROWS_JSON)
        print(f"Saved the rendered rows to {ROWS_JSON}")
if len(texts) < 0.97 * NUM_CALIBRATION_SAMPLES:
    die(f"only {len(texts)} rows rendered")
dataset = tokenize_text_dataset(Dataset.from_dict({"text": texts}), tokenizer, MAX_SEQUENCE_LENGTH)

per = collections.defaultdict(collections.Counter)
for src, ids in zip(sources, dataset["input_ids"]):
    per[src]["rows"] += 1
    per[src]["tokens"] += len(ids)
    per[src]["cut"] += int(len(ids) >= MAX_SEQUENCE_LENGTH)
    present = set(ids)
    for m, i in marker_ids.items():
        per[src][m] += int(i in present)
tot_rows = sum(c["rows"] for c in per.values())
tot_tok = sum(c["tokens"] for c in per.values())
print(f"  {'source':<24} {'rows':>5} {'row %':>6} {'token %':>8} {'cut':>4}  rows holding " + " ".join(m.strip("<|>") for m in MARKERS))
for src, c in sorted(per.items(), key=lambda kv: -kv[1]["tokens"]):
    print(f"  {src:<24} {c['rows']:>5} {c['rows'] / tot_rows:>6.1%} {c['tokens'] / tot_tok:>8.1%} {c['cut']:>4}  "
          + " ".join(f"{c[m]:>{len(m.strip('<|>'))}}" for m in MARKERS))
print(f"  total {tot_rows} rows, {tot_tok / 1e6:.2f} M tokens")
for m, floor in MARKERS.items():
    share = sum(c[m] for c in per.values()) / tot_rows
    print(f"  {m:<22} in {share:.1%} of the rows (floor {floor:.0%})")
    if share < floor:
        die(f"{m} survives in {share:.1%} of the rows; the calibration set does not cover it")
foreign = {t: sum(t in s for s in texts) for t in FOREIGN}
print(f"  other families' inline tags left in the text: {foreign}")
if max(foreign.values()) > 0.01 * tot_rows:
    die(f"unconverted inline tags in the rendered rows: {foreign}")

# --- 2. What will GPTQ touch? (no weights loaded yet) ---
print("\n[2/5] Target modules on the real architecture ...", flush=True)
expected_modules = simulate_targets(BASE_MODEL)

if DRY_DATA:
    print("\nDRY_DATA=1: stopping before the model load.")
    sys.exit(0)

# --- 3. Load ---
print("\n[3/5] Loading the model ...", flush=True)
t0 = time.time()
load_kw = {}
if DEVICE_MAP == "auto":
    import torch

    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        die("CALIB_DEVICE_MAP=auto but no CUDA device is visible (set CALIB_GPUS)")
    gib = os.environ.get("CALIB_MAX_GPU_GIB", "8,20").split(",")
    gib = (gib + [gib[-1]] * n_gpu)[:n_gpu]
    load_kw["max_memory"] = {i: f"{g}GiB" for i, g in enumerate(gib)}
    load_kw["max_memory"]["cpu"] = os.environ.get("CALIB_MAX_CPU_GIB", "44") + "GiB"
    print(f"max_memory={load_kw['max_memory']}")
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map=DEVICE_MAP, dtype="auto", **load_kw)
print(f"Model loaded in {time.time() - t0:.0f}s ({type(model).__name__})")
placed = collections.Counter(str(v) for v in (getattr(model, "hf_device_map", None) or {}).values())
if placed:
    print(f"modules per device: {dict(placed)}")

# --- 4. GPTQ ---
print("\n[4/5] GPTQ calibration ...", flush=True)
if SAVE_REHEARSAL:
    from llmcompressor.modifiers.quantization import QuantizationModifier  # noqa: E402

    print("SAVE_REHEARSAL=1: data-free rounding instead of GPTQ; the output is NOT a model to ship")
    recipe = QuantizationModifier(targets="Linear", scheme="W4A16", ignore=IGNORE)
else:
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=IGNORE, offload_hessians=OFFLOAD_HESSIANS)
tracker = ExpertUtilizationTracker(model, top_k=model.config.num_experts_per_tok)

t0 = time.time()
if SAVE_REHEARSAL:
    oneshot(model=model, recipe=recipe)
else:
    oneshot(
        model=model,
        dataset=dataset,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=len(dataset),
        processor=tokenizer,
        # every expert sees every token; only routed outputs feed the next layer
        moe_calibrate_all_experts=True,
        sequential_offload_device=ACT_DEVICE,
    )
elapsed = time.time() - t0
print(f"\nGPTQ complete in {elapsed / 3600:.1f}h ({elapsed:.0f}s)")

n_quantized = sum(1 for _, m in model.named_modules() if getattr(m, "quantization_scheme", None) is not None)
count_ok = n_quantized == expected_modules
print(f"quantized modules: {n_quantized} (expected {expected_modules})")

# --- 5. Save ---
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("\n" + tracker.summary())
tracker.dump_json(os.path.join(OUTPUT_DIR, "expert_utilization.json"))

def cuda_report(tag):
    import torch

    if not torch.cuda.is_available():
        return
    cells = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        cells.append(f"GPU {i} used {(total - free) / 2**30:.1f} GiB, peak allocated "
                     f"{torch.cuda.max_memory_allocated(i) / 2**30:.1f} GiB")
    print(f"cuda memory {tag}: " + "; ".join(cells), flush=True)


# The save packs each weight on the device that holds it. Hand back everything
# calibration left cached on the cards first, and report the room that is left.
import gc  # noqa: E402

import torch  # noqa: E402

cuda_report("after calibration")
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
cuda_report("before the save")
print(f"\n[5/5] Saving to {OUTPUT_DIR} ...", flush=True)
model.save_pretrained(OUTPUT_DIR, save_compressed=True)
cuda_report("after the save")
tokenizer.save_pretrained(OUTPUT_DIR)
# the template ships byte for byte
src_tpl, dst_tpl = os.path.join(BASE_MODEL, "chat_template.jinja"), os.path.join(OUTPUT_DIR, "chat_template.jinja")
if os.path.exists(src_tpl) and not (os.path.exists(dst_tpl) and filecmp.cmp(src_tpl, dst_tpl, shallow=False)):
    shutil.copyfile(src_tpl, dst_tpl)
    print("chat_template.jinja copied from the base (the tokenizer's own save differed or wrote none)")

# transformers rewrites the config in its current schema on save and drops keys
# the serving stack still reads: without `first_k_dense_replace` SGLang builds
# layer 0 as an MoE block, loads nothing into it and returns NaN on every
# request. Put back every base key the save dropped.
cfg_path = os.path.join(OUTPUT_DIR, "config.json")
with open(os.path.join(BASE_MODEL, "config.json")) as fh:
    base_cfg = json.load(fh)
with open(cfg_path) as fh:
    out_cfg = json.load(fh)
restored = {k: v for k, v in base_cfg.items() if k not in out_cfg}
if restored:
    out_cfg.update(restored)
    with open(cfg_path + ".tmp", "w") as fh:
        json.dump(out_cfg, fh, indent=2)
    os.replace(cfg_path + ".tmp", cfg_path)
    print(f"config.json: restored base keys the save dropped: {restored}")

from safetensors import safe_open  # noqa: E402

packed = 0
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.endswith(".safetensors"):
        with safe_open(os.path.join(OUTPUT_DIR, f), "pt") as sf:
            packed += sum(k.endswith(".weight_packed") for k in sf.keys())
print(f"packed tensors on disk: {packed} (expected {expected_modules})")
if not count_ok or packed != expected_modules:
    die(f"module count is off (in memory {n_quantized}, on disk {packed}, expected {expected_modules}); "
        f"the output is saved for inspection, do not ship it")
print(f"Saved to {OUTPUT_DIR}")
print(f"Next: python scripts/quantize/convert_moe_ct_to_awq.py {OUTPUT_DIR} <awq dir> --group-size 128")
print(f"      python scripts/eval/check_awq_scales.py <awq dir> --base {BASE_MODEL}")
