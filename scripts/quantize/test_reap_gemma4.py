#!/usr/bin/env python3
"""Miniature validation of run_reap.py on the Gemma 4 A4B layout — no 52 GB
model load, CPU only, well under a minute.

Gemma 4 26B A4B (transformers `Gemma4ForConditionalGeneration`): every decoder
layer runs a dense `mlp` and, in parallel, an MoE block owned by the layer
itself — `router` (`proj.weight [E, H]`, `per_expert_scale [E]`, `scale [H]`)
and `experts` (fused stacks `gate_up_proj [E, 2I, H]`, `down_proj [E, H, I]`)
— and sums the two. Only the MoE half is prunable. The fused stacks are the
on-disk layout too, so no unfuse helper is involved.

A tiny random-init model of the real class (3 layers, 16 experts, top-2,
vision + audio towers; hidden_size == num_experts on purpose, so slicing the
[hidden] `router.scale` by mistake cannot hide behind a shape error) checks:

  1. layer discovery: one MoE block per decoder layer, owned by the layer; the
     dense `mlp` is not one; a dense (no-MoE) Gemma 4 has none;
  2. config helpers: loader class, expert counts (`top_k_experts`), expected
     MoE layers, count update on `text_config`;
  3. saliency: the tracker equals a token-by-token reference of
     sum_t |gate| * ||expert(x_t)||_2 computed from the fused weights, and
     leaves the model's output bit-identical;
  4. the same under accelerate offload (weights on `meta` outside forward);
  5. prune exactness: the pruned model equals the original with the pruned
     experts masked out of the router, and equals the unmasked original on an
     input whose routing stays inside the survivors;
  6. the pruned checkpoint reloads with the stock class in a fresh process
     that never imports run_reap or a patch, config counts updated;
  7. every non-MoE tensor (vision tower, audio tower, embeddings, dense mlp,
     attention, norms, `router.scale`) is bit-identical to the source and
     every MoE tensor is the survivor rows of the source;
  8. the stream (shard-slicing) stage writes the same tensors as the in-memory
     stage, and refuses layouts it would leave half-pruned;
  9. header-only layout scan;
 10. the command line end to end: --preflight, observe + reload save,
     --survivors-from + stream save.

Run in the `quant` env (transformers + torch). Exit 0 = all pass.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, whatever the caller exported
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

import contextlib
import copy
import io
import json
import shutil
import subprocess
import sys
import tempfile

_TMP = tempfile.mkdtemp(prefix="reap-gemma4-")
os.environ["HF_DATASETS_CACHE"] = os.path.join(_TMP, "datasets-cache")  # step 10 builds a 6-row dataset

import torch
import torch.nn.functional as F

torch.set_num_threads(2)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_reap as R  # noqa: E402
import transformers  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig  # noqa: E402

transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

E, TOP_K, H, I, LAYERS, KEEP = 16, 2, 16, 8, 3, 10
TEXT = dict(vocab_size=64, hidden_size=H, intermediate_size=32, num_hidden_layers=LAYERS, num_attention_heads=2,
            num_key_value_heads=1, head_dim=8, global_head_dim=8, num_global_key_value_heads=1,
            enable_moe_block=True, num_experts=E, top_k_experts=TOP_K, moe_intermediate_size=I,
            max_position_embeddings=64, sliding_window=8, hidden_size_per_layer_input=0,
            vocab_size_per_layer_input=64,
            layer_types=["sliding_attention", "sliding_attention", "full_attention"])
VISION = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
              num_key_value_heads=2, head_dim=8, patch_size=4, position_embedding_size=16, pooling_kernel_size=2)
AUDIO = dict(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, subsampling_conv_channels=[4, 4],
             conv_kernel_size=3, output_proj_dims=16, attention_chunk_size=4, attention_context_left=5)


def layers_of(model):
    return model.model.language_model.layers


def raw_tensors(path):
    out = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            out.update(load_file(os.path.join(path, f)))
    return out


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# --- the source checkpoint: real class, BF16 on disk like the real one --------
cfg = Gemma4Config(text_config=dict(TEXT), vision_config=dict(VISION), audio_config=dict(AUDIO))
cls = R.pick_model_class(cfg)
torch.manual_seed(0)
seed_model = cls.from_config(cfg).eval()
g = torch.Generator().manual_seed(1)
with torch.no_grad():  # give every MoE tensor distinct, non-default values so a wrong slice shows
    for name, p in seed_model.named_parameters():
        if name.endswith("router.proj.weight"):
            p.copy_(torch.randn(p.shape, generator=g) * 2.0)
        elif name.endswith("router.per_expert_scale") or name.endswith("router.scale"):
            p.copy_(torch.rand(p.shape, generator=g) + 0.5)
        elif ".experts." in name:
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    for layer in layers_of(seed_model):
        layer.router.per_expert_scale[3].neg_()  # a negative gate: saliency takes |gate|
SRC = os.path.join(_TMP, "src")
seed_model.to(torch.bfloat16).save_pretrained(SRC)
for extra in ("chat_template.jinja", "preprocessor_config.json", "processor_config.json"):
    with open(os.path.join(SRC, extra), "w") as f:
        f.write("{}" if extra.endswith(".json") else "{{ messages }}")
del seed_model
src_raw = raw_tensors(SRC)
assert {t.dtype for t in src_raw.values()} == {torch.bfloat16}, {t.dtype for t in src_raw.values()}
base = cls.from_pretrained(SRC, dtype=torch.float32).eval()  # exact upcast of the BF16 weights
gen = torch.Generator().manual_seed(2)
samples = [torch.randint(3, 64, (1, n), generator=gen) for n in (12, 9, 14, 7)]

# [1] layer discovery ---------------------------------------------------------
assert type(base).__name__ == "Gemma4ForConditionalGeneration", type(base)
blocks = R.discover_moe_blocks(base)
assert sorted(blocks) == list(range(LAYERS)), sorted(blocks)
for L, blk in blocks.items():
    layer = layers_of(base)[L]
    assert blk.owner is layer and blk.router is layer.router and blk.experts is layer.experts, blk.name
    assert blk.name == f"model.language_model.layers.{L}" and blk.fused and blk.num_experts == E, blk
    assert (type(layer).__name__, type(layer.router).__name__, type(layer.experts).__name__) == (
        "Gemma4TextDecoderLayer", "Gemma4TextRouter", "Gemma4TextExperts")
    assert tuple(layer.experts.gate_up_proj.shape) == (E, 2 * I, H) and tuple(layer.experts.down_proj.shape) == (E, H, I)
    assert tuple(layer.router.proj.weight.shape) == (E, H) and tuple(layer.router.per_expert_scale.shape) == (E,)
    assert tuple(layer.router.scale.shape) == (H,)
    assert type(layer.mlp).__name__ == "Gemma4TextMLP" and not hasattr(layer.mlp, "experts")  # the dense half
dense_cfg = Gemma4TextConfig(**dict(TEXT, enable_moe_block=False, num_experts=None, top_k_experts=None,
                                    moe_intermediate_size=None))
assert R.discover_moe_blocks(AutoModelForCausalLM.from_config(dense_cfg)) == {}
try:
    R.read_expert_counts(dense_cfg)
    raise AssertionError("a dense Gemma 4 config was read as MoE")
except ValueError:
    pass
print(f"[1] discovery: {LAYERS} MoE blocks, each owned by its decoder layer (router + fused experts "
      f"[{E}, {2 * I}, {H}] / [{E}, {H}, {I}]); dense mlp skipped; dense Gemma 4 -> 0 blocks")

# [2] config helpers ----------------------------------------------------------
assert cls is AutoModelForImageTextToText
assert R.pick_model_class(cfg.get_text_config()) is AutoModelForCausalLM
assert R.read_expert_counts(cfg) == (E, TOP_K) and R.read_expert_counts(cfg.get_text_config()) == (E, TOP_K)
assert R.expected_moe_layers(cfg) == list(range(LAYERS)) and R.expected_moe_layers(dense_cfg) == []
cfg_copy = copy.deepcopy(cfg)
assert R.set_expert_counts(cfg_copy, KEEP) == [("text", "num_experts")]
assert json.loads(cfg_copy.to_json_string())["text_config"]["num_experts"] == KEEP
assert cfg_copy.text_config.top_k_experts == TOP_K and cfg.text_config.num_experts == E
assert R.text_forward_module(base) is base
print(f"[2] config: {type(cfg).__name__} -> {cls.__name__}, read_expert_counts -> ({E}, {TOP_K}) via top_k_experts, "
      f"expected MoE layers 0-{LAYERS - 1}, set_expert_counts -> text_config.num_experts")


# [3] saliency vs a token-by-token reference ----------------------------------
def reference_saliency(model, batches):
    """sum_t |gate_t_E| * ||expert_E(x_t)||_2 from the fused weights, one (token, slot) at a time.
    Routing weights and the experts' input are read off the router / pre-norm outputs."""
    act = ACT2FN[model.config.get_text_config().hidden_activation]
    sal = {L: torch.zeros(E, dtype=torch.float64) for L in range(LAYERS)}
    cnt = {L: torch.zeros(E, dtype=torch.int64) for L in range(LAYERS)}
    seen, hooks = {}, []
    for L, layer in enumerate(layers_of(model)):
        hooks.append(layer.router.register_forward_hook(
            lambda m, i, o, L=L: seen.__setitem__(("route", L), (o[1].detach(), o[2].detach()))))
        hooks.append(layer.pre_feedforward_layernorm_2.register_forward_hook(
            lambda m, i, o, L=L: seen.__setitem__(("x", L), o.detach())))
    with torch.no_grad():
        for ids in batches:
            logits(model, ids)
            for L, layer in enumerate(layers_of(model)):
                (w, idx), x = seen[("route", L)], seen[("x", L)]
                for t in range(x.shape[0]):
                    for k in range(idx.shape[1]):
                        e = int(idx[t, k])
                        gate, up = F.linear(x[t], layer.experts.gate_up_proj[e]).chunk(2, dim=-1)
                        y = F.linear(act(gate) * up, layer.experts.down_proj[e])
                        sal[L][e] += abs(float(w[t, k])) * float(y.norm())
                        cnt[L][e] += 1
    for h in hooks:
        h.remove()
    return sal, cnt


ref_sal, ref_cnt = reference_saliency(base, samples)
plain = [logits(base, ids) for ids in samples]
tracker = R.REAPSaliencyTracker(base, top_k=TOP_K, verbose=False)
assert sorted(tracker.saliency) == list(range(LAYERS))
observed = [logits(base, ids) for ids in samples]
assert all(torch.equal(a, b) for a, b in zip(plain, observed)), "the observer changed the model output"
n_tok = sum(ids.numel() for ids in samples)
for L in range(LAYERS):
    sal = tracker.saliency[L]
    assert sal.shape == (E,) and sal.dtype == torch.float64, (sal.shape, sal.dtype)
    assert torch.equal(tracker.routed_tokens[L], ref_cnt[L]) and int(ref_cnt[L].sum()) == n_tok * TOP_K
    assert torch.allclose(sal, ref_sal[L], rtol=1e-5, atol=1e-9), (L, (sal - ref_sal[L]).abs().max())
    assert (sal > 0).sum() >= TOP_K and bool((sal[ref_cnt[L] == 0] == 0).all())
    assert sal[3] > 0, "expert 3 has a negative per_expert_scale: |gate| must still count"
tracker.remove()
assert all("forward" not in vars(layer.experts) for layer in layers_of(base)), "observer left behind"
assert all(torch.equal(a, logits(base, ids)) for a, ids in zip(plain, samples))
survivors = tracker.survivors_per_layer(KEEP)
assert sorted(survivors) == list(range(LAYERS)) and all(len(s) == KEEP and s == sorted(s) for s in survivors.values())
worst = max(float(((tracker.saliency[L] - ref_sal[L]).abs() / ref_sal[L].clamp_min(1e-12)).max()) for L in range(LAYERS))
print(f"[3] saliency: {LAYERS} layers x [{E}] float64, equals the token-by-token reference (max rel err {worst:.1e}), "
      f"{n_tok * TOP_K} routed (token, slot) pairs per layer, model output bit-identical; "
      f"survivors layer 0 = {survivors[0]}")

# [4] the same under accelerate offload ---------------------------------------
off = cls.from_pretrained(SRC, device_map="auto", max_memory={"cpu": 40_000}, dtype=torch.float32,
                          offload_folder=os.path.join(_TMP, "offload")).eval()
for layer in layers_of(off):
    assert layer.experts.gate_up_proj.device.type == "meta" and hasattr(layer.experts, "_old_forward"), off.hf_device_map
tracker_off = R.REAPSaliencyTracker(off, top_k=TOP_K, verbose=False)
off_logits = [logits(off, ids) for ids in samples]
for L in range(LAYERS):
    assert torch.allclose(tracker_off.saliency[L], tracker.saliency[L], rtol=1e-6, atol=1e-12), L
    assert torch.equal(tracker_off.routed_tokens[L], tracker.routed_tokens[L])
tracker_off.remove()
assert all(layer.experts.gate_up_proj.device.type == "meta" for layer in layers_of(off))
assert max(rel(a, b) for a, b in zip(off_logits, plain)) < 1e-5
print(f"[4] offload: experts on `meta` outside forward (device_map {sorted(set(off.hf_device_map.values()))}), "
      f"observer wraps _old_forward, saliency == in-RAM saliency")
del off, tracker_off

# [5] prune exactness -----------------------------------------------------------
# float64 for a tight tolerance; torch's grouped_mm kernel has no float64, so these copies use the
# class's own (eager) experts forward. Steps 3, 4, 8 and 10 run the default kernel.
base64 = copy.deepcopy(base).double()
base64.set_experts_implementation("eager")
samples_b = [torch.randint(3, 64, (1, n), generator=gen) for n in (12, 10, 13)]
masked = copy.deepcopy(base64)
for L, layer in enumerate(layers_of(masked)):
    gone = torch.ones(E, dtype=torch.bool)
    gone[survivors[L]] = False
    layer.router.proj.register_forward_hook(lambda m, i, o, gone=gone: o.masked_fill(gone, float("-inf")))
pruned64 = copy.deepcopy(base64)
R.prune_model(pruned64, survivors)
for L, layer in enumerate(layers_of(pruned64)):
    assert tuple(layer.router.proj.weight.shape) == (KEEP, H) and layer.router.proj.out_features == KEEP
    assert tuple(layer.router.per_expert_scale.shape) == (KEEP,) and layer.experts.num_experts == KEEP
    assert tuple(layer.experts.gate_up_proj.shape) == (KEEP, 2 * I, H) and tuple(layer.experts.down_proj.shape) == (KEEP, H, I)
    assert torch.equal(layer.router.scale, layers_of(base64)[L].router.scale)  # [hidden] == [num_experts] here
    assert all(torch.equal(a, b) for a, b in zip(layer.mlp.parameters(), layers_of(base64)[L].mlp.parameters()))
err_masked = max(rel(logits(pruned64, ids), logits(masked, ids)) for ids in samples + samples_b)
changed = max(rel(logits(pruned64, ids), logits(base64, ids)) for ids in samples + samples_b)
assert err_masked < 1e-9, err_masked
assert changed > 1e-3, f"pruning {E - KEEP} experts changed nothing ({changed}) — the comparison has no power"

probe = torch.randint(3, 64, (1, 4), generator=gen)  # 4 tokens x top-2 -> at most 8 experts per layer
used, hooks = {}, []
for L, layer in enumerate(layers_of(base64)):
    hooks.append(layer.router.register_forward_hook(lambda m, i, o, L=L: used.__setitem__(L, set(o[2].flatten().tolist()))))
probe_ref = logits(base64, probe)
for h in hooks:
    h.remove()
inside = {L: sorted(used[L] | set([e for e in range(E) if e not in used[L]][:KEEP - len(used[L])])) for L in used}
assert all(len(s) == KEEP and used[L] <= set(s) for L, s in inside.items())
pruned_in = copy.deepcopy(base64)
R.prune_model(pruned_in, inside)
err_inside = rel(logits(pruned_in, probe), probe_ref)
assert err_inside < 1e-9, err_inside
print(f"[5] prune {E}->{KEEP}: pruned == original with pruned experts masked out of the router "
      f"(max rel err {err_masked:.1e} over {len(samples + samples_b)} inputs; vs unmasked original {changed:.1e}); "
      f"routing inside the survivors -> pruned == original (rel err {err_inside:.1e}); router.scale and dense mlp untouched")
del base64, masked, pruned64, pruned_in

# [6] in-memory save stage, reloaded by the stock class in a fresh process -----
MEM = os.path.join(_TMP, "pruned-reload")
m = cls.from_pretrained(SRC, dtype=torch.bfloat16).eval()  # the reload save stage of run_reap.main
R.prune_model(m, survivors)
assert R.set_expert_counts(m.config, KEEP) == [("text", "num_experts")]
m.save_pretrained(MEM)
del m
pruned = cls.from_pretrained(MEM, dtype=torch.float32).eval()
CHILD = r"""
import json, sys, torch
from transformers import AutoConfig, AutoModelForImageTextToText
path, ids = sys.argv[1], torch.tensor(json.loads(sys.argv[2]))
cfg = AutoConfig.from_pretrained(path)
model, info = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32, output_loading_info=True)
assert not [m for m in sys.modules if m == "run_reap" or m.endswith("_unfused_experts")], "a patch was imported"
layer = model.model.language_model.layers[0]
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False).logits
print(json.dumps({"cls": type(model).__name__, "num_experts": cfg.text_config.num_experts,
                  "top_k": cfg.text_config.top_k_experts, "gate_up": list(layer.experts.gate_up_proj.shape),
                  "proj": list(layer.router.proj.weight.shape),
                  "problems": {k: len(v) for k, v in info.items() if v}, "logits": out.flatten().tolist()}))
"""
child = subprocess.run([sys.executable, "-c", CHILD, MEM, json.dumps(samples[0].tolist())],
                       capture_output=True, text=True, timeout=120)
assert child.returncode == 0, child.stderr[-2000:]
got = json.loads(child.stdout.strip().splitlines()[-1])
assert got["cls"] == "Gemma4ForConditionalGeneration" and (got["num_experts"], got["top_k"]) == (KEEP, TOP_K), got["cls"]
assert got["gate_up"] == [KEEP, 2 * I, H] and got["proj"] == [KEEP, H] and not got["problems"], got["problems"]
assert torch.allclose(torch.tensor(got["logits"]), logits(pruned, samples[0]).flatten(), rtol=1e-5, atol=1e-7)
assert R.read_expert_counts(AutoConfig.from_pretrained(MEM)) == (KEEP, TOP_K)
print(f"[6] reload: fresh process, stock {got['cls']} via AutoModelForImageTextToText, no run_reap / patch "
      f"imported, no missing / unexpected / mismatched keys, text_config.num_experts={got['num_experts']} "
      f"top_k_experts={got['top_k']}, logits match")


# [7] non-MoE tensors bit-identical, MoE tensors = survivor rows -----------------
def check_against_source(path):
    out = raw_tensors(path)
    assert out.keys() == src_raw.keys(), sorted(set(out) ^ set(src_raw))[:5]
    n_moe = 0
    for key, t in src_raw.items():
        mk = R._match_moe_key(key)
        if mk:
            t = t.index_select(0, torch.tensor(survivors[int(mk.group("layer"))]))
            n_moe += 1
        assert out[key].dtype == t.dtype and out[key].shape == t.shape and torch.equal(out[key], t), key
    return len(out) - n_moe, n_moe


n_other, n_moe = check_against_source(MEM)
groups = {p: sum(k.startswith(p) for k in src_raw) for p in
          ("model.vision_tower.", "model.audio_tower.", "model.embed_vision.", "model.embed_audio.")}
assert all(groups.values()), groups
assert n_moe == 4 * LAYERS and sum(k.endswith("router.scale") for k in src_raw) == LAYERS
assert sum(k.startswith("model.language_model.layers.") and ".mlp." in k for k in src_raw) == 3 * LAYERS
print(f"[7] in-memory save vs source: {n_other} non-MoE tensors bit-identical (vision {groups['model.vision_tower.']}, "
      f"audio {groups['model.audio_tower.']}, embed_vision / embed_audio, dense mlp, router.scale, ...), "
      f"{n_moe} MoE tensors == source rows of the survivors, all BF16")

# [8] stream stage == in-memory stage -------------------------------------------
STREAM = os.path.join(_TMP, "pruned-stream")
info = R.stream_prune_checkpoint(SRC, STREAM, survivors, E, max_shard_bytes=4096)
assert info["shards"] > 1 and info["config_levels_written"] == [("text", "num_experts")], info
assert {"chat_template.jinja", "preprocessor_config.json", "processor_config.json"} <= set(info["files_copied"])
assert check_against_source(STREAM) == (n_other, n_moe)
mem_raw, stream_raw = raw_tensors(MEM), raw_tensors(STREAM)
assert mem_raw.keys() == stream_raw.keys()
assert all(torch.equal(mem_raw[k], stream_raw[k]) and mem_raw[k].dtype == stream_raw[k].dtype for k in mem_raw)
streamed = cls.from_pretrained(STREAM, dtype=torch.float32).eval()
assert R.read_expert_counts(streamed.config) == (KEEP, TOP_K)
sa, sb = pruned.state_dict(), streamed.state_dict()
assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
assert all(float((logits(pruned, ids) - logits(streamed, ids)).abs().max()) == 0.0 for ids in samples)
for bad_survivors, needle in (({L: survivors[L] for L in range(LAYERS - 1)}, "have no survivors"),
                              ({**survivors, 99: survivors[0]}, "sliced no router")):
    try:
        R.stream_prune_checkpoint(SRC, os.path.join(_TMP, "bad"), bad_survivors, E)
        raise AssertionError(f"stream prune accepted a half-pruned layout ({needle})")
    except RuntimeError as e:
        assert needle in str(e), e
    assert not os.path.exists(os.path.join(_TMP, "bad")), "a refused stream prune wrote files"
print(f"[8] stream vs in-memory ({info['shards']} shards): {len(mem_raw)} tensors bit-equal incl. dtype, loaded "
      f"state dicts equal, logits Δ = 0; missing / unknown layer -> RuntimeError before any write")

# [9] header-only layout scan ---------------------------------------------------
scan = R.scan_checkpoint_layout(SRC, E)
assert sorted(scan) == list(range(LAYERS))
assert all(c == {"gate": 2, "experts": 2, "owner": f"model.language_model.layers.{L}", "fused": True, "side": []}
           for L, c in scan.items()), scan
assert all(c["gate"] == 2 and c["experts"] == 2 for c in R.scan_checkpoint_layout(STREAM, KEEP).values())
try:
    R.scan_checkpoint_layout(SRC, E + 1)
    raise AssertionError("scan accepted the wrong expert count")
except RuntimeError as e:
    assert "first dim" in str(e), e
print(f"[9] scan: {LAYERS} layers x (router.proj.weight + router.per_expert_scale, experts.gate_up_proj + "
      f"experts.down_proj), fused; wrong expert count -> RuntimeError")


# [10] the command line, end to end ----------------------------------------------
def run_cli(*argv):
    buf, old_argv, code = io.StringIO(), sys.argv, 0
    sys.argv = ["run_reap.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            R.main()
    except SystemExit as e:
        code = e.code
    except Exception:
        print(buf.getvalue())
        raise
    finally:
        sys.argv = old_argv
    return code, buf.getvalue()


from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

vocab = {"<pad>": 0, "<bos>": 1, "<unk>": 2, **{f"w{i}": 3 + i for i in range(50)}}
tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
                                     bos_token="<bos>").save_pretrained(SRC)
CALIB = os.path.join(_TMP, "calib")
os.makedirs(CALIB)
with open(os.path.join(CALIB, "train.jsonl"), "w") as f:
    for i in range(6):
        f.write(json.dumps({"text": " ".join(f"w{(i * 7 + j * 3) % 50}" for j in range(10 + i))}) + "\n")
common = ["--model", SRC, "--keep-experts", str(KEEP), "--dataset", CALIB, "--num-samples", "6", "--max-length", "16"]

code, text = run_cli(*common, "--save-path", os.path.join(_TMP, "none"), "--preflight")
assert code == 0 and f"num_experts={E}, top_k={TOP_K}" in text and "Preflight: OK" in text, text
assert f"Layout:   {LAYERS} MoE layers" in text and "fused expert stacks" in text and "— match" in text, text
QUANT = os.path.join(_TMP, "quantized")
shutil.copytree(SRC, QUANT)
qcfg = json.load(open(os.path.join(QUANT, "config.json")))
qcfg["quantization_config"] = {"quant_method": "awq", "bits": 4}
json.dump(qcfg, open(os.path.join(QUANT, "config.json"), "w"))
code, text = run_cli(*common[2:], "--model", QUANT, "--save-path", os.path.join(_TMP, "none"), "--preflight")
assert code == 1 and "Quantized:" in text and "Preflight: FAIL" in text, text

CLI_RELOAD, CLI_STREAM = os.path.join(_TMP, "cli-reload"), os.path.join(_TMP, "cli-stream")
code, text = run_cli(*common, "--save-path", CLI_RELOAD, "--save-mode", "reload")
assert code == 0 and "observation done: 6/6 samples" in text and "stage=saved" in text, text
assert f"{LAYERS} fused-stack" in text, text
report = json.load(open(os.path.join(CLI_RELOAD, "reap_report.json")))
cli_survivors = {int(L): s for L, s in report["survivors_per_layer"].items()}
assert report["stage"] == "saved" and report["samples_observed"] == 6 and sorted(cli_survivors) == list(range(LAYERS))
# the reload save was checked against the source shard headers: every tensor there, same names, shapes, dtypes
assert report["reload_layout_check"] == {"tensors": len(src_raw), "added": [], "dtype_changes": {}}, report["reload_layout_check"]
assert all(len(s) == KEEP for s in cli_survivors.values())
assert all(len(report["saliency_per_layer"][str(L)]) == E and sum(report["routed_tokens_per_layer"][str(L)]) > 0
           for L in range(LAYERS))
code, text = run_cli(*common, "--save-path", CLI_STREAM, "--save-mode", "stream",
                     "--survivors-from", os.path.join(CLI_RELOAD, "reap_report.json"))
assert code == 0 and "observation skipped" in text and "stage=saved" in text, text
a, b = raw_tensors(CLI_RELOAD), raw_tensors(CLI_STREAM)
assert a.keys() == b.keys() == src_raw.keys()
assert all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
for key, t in src_raw.items():
    mk = R._match_moe_key(key)
    want = t.index_select(0, torch.tensor(cli_survivors[int(mk.group("layer"))])) if mk else t
    assert torch.equal(a[key], want), key
final = cls.from_pretrained(CLI_STREAM, dtype=torch.float32).eval()
assert R.read_expert_counts(final.config) == (KEEP, TOP_K) and logits(final, samples[0]).shape == (1, 12, 64)
assert os.path.exists(os.path.join(CLI_STREAM, "chat_template.jinja")) and os.path.exists(os.path.join(CLI_STREAM, "tokenizer.json"))
print(f"[10] command line: --preflight OK (and FAIL on a quantized copy); observe 6 samples + reload save (shard "
      f"headers checked against the source: nothing lost, added or retyped); --survivors-from + stream save -> "
      f"{len(a)} tensors bit-equal to the reload save, loads with {KEEP} experts")

shutil.rmtree(_TMP, ignore_errors=True)
print(f"\nALL PASS — run_reap on the Gemma 4 parallel dense+MoE layout validated in miniature "
      f"(transformers {transformers.__version__}, torch {torch.__version__}).")
