#!/usr/bin/env python3
"""Miniature validation of run_reap.py on the Nemotron-H (Mamba2 hybrid) layout
— no 60 GB model load, CPU only, well under a minute.

Nemotron-3-Nano: `hybrid_override_pattern` gives one block per layer — M =
Mamba2, * = attention, E = MoE — and only the E layers carry experts, as
`layers.<L>.mixer` {`gate` (`weight [E, H]` + the `e_score_correction_bias [E]`
buffer), `experts`, `shared_experts`}. Routing is sigmoid scores, top-k chosen
on score + bias, weights = the chosen scores normalised and scaled. On disk the
experts are per-expert keys (`mixer.experts.<i>.{up,down}_proj.weight`). In
memory there are two layouts, and both are checked here:

  * native — transformers' own `NemotronHForCausalLM`: fused stacks
    (`experts.up_proj [E, I, H]`, `experts.down_proj [E, H, I]`), bridged to
    the per-expert keys by its conversion mapping (steps 1-12);
  * remote code — the `modeling_nemotron_h.py` shipped inside the checkpoint,
    which is what `trust_remote_code=True` (and so the Omni wrapper) loads: a
    per-expert ModuleList (steps 13-16). Needs a checkpoint directory carrying
    that code; skipped, and said so, when there is none
    (REAP_NEMOTRON_REMOTE_CODE overrides the default path).

A tiny random-init model (pattern ME*EME -> MoE layers 1, 3, 5; 16 experts,
top-2) checks, per layout:

  1 / 13. layer discovery: MoE blocks exactly on the E layers — Mamba2 and
          attention mixers are skipped — plus the config helpers;
  3 / 14. saliency equals a token-by-token reference that re-derives the
          routing from the gate weights; the model output is untouched;
  4 / 14. the same under accelerate dispatch with disk offload;
  5 / 15. prune exactness: pruned == original with the pruned experts masked
          out of the routing, and == the unmasked original on an input whose
          routing stays inside the survivors;
  6 / 16. the pruned checkpoint reloads with the stock class in a fresh
          process that never imports run_reap or a patch;
  7 / 15. every non-MoE tensor (Mamba2, attention, shared_experts, embeddings,
          norms) is bit-identical to the source; MoE tensors are the
          survivors' — renumbered per-expert keys, router rows;
  8 / 15. the stream (shard-slicing) stage writes the same tensors as the
          in-memory prune;
  9.      header-only scan, and the Omni wrapper's on-disk layout
          (`language_model.` prefix, `llm_config`, vision / sound tensors);
 10.      `text_forward_module` for a wrapper whose forward needs images;
 11 / 16. the command line end to end;
 12.      the load and save tripwires: a weight the checkpoint lacks, a
          checkpoint tensor the class drops on save;
 17.      the real Omni config classes around a shrunken `llm_config`: the
          language model loaded alone through transformers' own class gives
          the logits and saliency of the checkpoint's own code (needs the
          remote code, like 13-16);
 18.      the Omni wrapper layout from the command line, the wrapper's model
          file never imported.

The two layouts save differently. The native class round-trips through
save_pretrained (the reload stage). The remote code does not on transformers
5.5: save_pretrained re-keys it through the built-in `nemotron_h` mapping, so
run_reap sends remote-code checkpoints through the stream stage only — step 15
shows the re-keying, step 16 the refusal.

Run in the `quant` env (transformers + torch). Exit 0 = all pass.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, whatever the caller exported
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

import contextlib
import copy
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from types import SimpleNamespace

_TMP = tempfile.mkdtemp(prefix="reap-nemotron-h-")
os.environ["HF_DATASETS_CACHE"] = os.path.join(_TMP, "datasets-cache")  # the CLI steps build a 6-row dataset
os.environ["HF_MODULES_CACHE"] = os.path.join(_TMP, "hf-modules")       # remote code is copied here, not ~/.cache

import torch
import torch.nn.functional as F

torch.set_num_threads(2)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_reap as R  # noqa: E402
import transformers  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig  # noqa: E402

transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

E, TOP_K, H, I, KEEP = 16, 2, 16, 8, 10
PATTERN = "ME*EME"
MOE = [i for i, c in enumerate(PATTERN) if c == "E"]  # [1, 3, 5]
TINY = dict(vocab_size=64, hidden_size=H, intermediate_size=32, hybrid_override_pattern=PATTERN,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
            mamba_num_heads=4, mamba_head_dim=8, ssm_state_size=8, mamba_n_groups=2, mamba_d_conv=4,
            mamba_expand=2, mamba_chunk_size=8, use_mamba_kernels=False, n_routed_experts=E, n_shared_experts=1,
            moe_intermediate_size=I, moe_shared_expert_intermediate_size=16, num_experts_per_tok=TOP_K,
            routed_scaling_factor=2.5, n_group=1, topk_group=1, norm_topk_prob=True)
# The MoE keys of the tiny checkpoint, spelled out independently of run_reap's own patterns.
MOE_KEY = re.compile(r"^(?P<owner>backbone\.layers\.(?P<layer>\d+)\.mixer)\."
                     r"(?:gate\.weight|gate\.e_score_correction_bias|experts\.(?P<expert>\d+)\.(?P<rest>(?:up|down)_proj\.weight))$")
BIAS = "gate.e_score_correction_bias"


def mixers(model):
    """{layer: MoE mixer} — `base_model` is `.model` on the native class, `.backbone` in the remote code."""
    return {L: model.base_model.layers[L].mixer for L in MOE}


def n_experts(mixer):
    ex = mixer.experts
    return len(ex) if isinstance(ex, torch.nn.ModuleList) else ex.up_proj.shape[0]


def expert_weights(mixer, e):
    ex = mixer.experts
    if isinstance(ex, torch.nn.ModuleList):
        return ex[e].up_proj.weight, ex[e].down_proj.weight
    return ex.up_proj[e], ex.down_proj[e]


def randomize(model, seed):
    """Distinct, non-default values on every MoE tensor (the bias buffer inits to zeros), so a wrong slice shows."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mixer in mixers(model).values():
            mixer.gate.weight.copy_(torch.randn(mixer.gate.weight.shape, generator=g) * 0.5)
            mixer.gate.e_score_correction_bias.copy_(torch.randn(E, generator=g) * 0.3)
            for p in mixer.experts.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)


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


def reference_saliency(model, batches):
    """sum_t |gate_t_E| * ||expert_E(x_t)||_2, one (token, slot) at a time, with the routing re-derived from
    the documented rule (n_group == 1): sigmoid scores; the top-k of score + e_score_correction_bias; weights =
    the chosen scores over their sum, times routed_scaling_factor; expert = down(act(up(x)))."""
    conf = model.config
    act = ACT2FN[conf.mlp_hidden_act]
    sal = {L: torch.zeros(E, dtype=torch.float64) for L in MOE}
    cnt = {L: torch.zeros(E, dtype=torch.int64) for L in MOE}
    seen, hooks = {}, []
    for L, mixer in mixers(model).items():
        hooks.append(mixer.register_forward_pre_hook(lambda m, inp, L=L: seen.__setitem__(L, inp[0].detach())))
    with torch.no_grad():
        for ids in batches:
            logits(model, ids)
            for L, mixer in mixers(model).items():
                x = seen[L].reshape(-1, H)
                scores = F.linear(x.float(), mixer.gate.weight.float()).sigmoid()
                idx = (scores + mixer.gate.e_score_correction_bias).topk(TOP_K, dim=-1).indices
                w = scores.gather(1, idx)
                w = w / (w.sum(-1, keepdim=True) + 1e-20) * conf.routed_scaling_factor
                for t in range(x.shape[0]):
                    for k in range(TOP_K):
                        e = int(idx[t, k])
                        up, down = expert_weights(mixer, e)
                        y = F.linear(act(F.linear(x[t], up)), down)
                        sal[L][e] += abs(float(w[t, k])) * float(y.float().norm())
                        cnt[L][e] += 1
    for h in hooks:
        h.remove()
    return sal, cnt


def check_saliency(model, batches):
    """Tracker vs reference on an in-RAM model; returns the (removed) tracker."""
    ref_sal, ref_cnt = reference_saliency(model, batches)
    plain = [logits(model, ids) for ids in batches]
    tracker = R.REAPSaliencyTracker(model, top_k=TOP_K, verbose=False)
    assert sorted(tracker.saliency) == MOE, sorted(tracker.saliency)
    assert all(torch.equal(a, logits(model, ids)) for a, ids in zip(plain, batches)), "the observer changed the output"
    n_tok = sum(ids.numel() for ids in batches)
    for L in MOE:
        sal = tracker.saliency[L]
        assert sal.shape == (E,) and sal.dtype == torch.float64, (sal.shape, sal.dtype)
        assert torch.equal(tracker.routed_tokens[L], ref_cnt[L]) and int(ref_cnt[L].sum()) == n_tok * TOP_K, L
        assert torch.allclose(sal, ref_sal[L], rtol=1e-5, atol=1e-9), (L, (sal - ref_sal[L]).abs().max())
        assert (sal > 0).sum() >= TOP_K and bool((sal[ref_cnt[L] == 0] == 0).all())
    tracker.remove()
    for mixer in mixers(model).values():
        assert "forward" not in vars(mixer.experts) and "route_tokens_to_experts" not in vars(mixer), "observer left behind"
    assert all(torch.equal(a, logits(model, ids)) for a, ids in zip(plain, batches))
    worst = max(float(((tracker.saliency[L] - ref_sal[L]).abs() / ref_sal[L].clamp_min(1e-12)).max()) for L in MOE)
    return tracker, worst, n_tok * TOP_K


def check_offload(loader, src, tracker, batches, plain):
    """Dispatch with disk offload: layer 1 stays resident, layers 3 and 5 sit on `meta` outside forward."""
    off = loader(src, device_map="auto", max_memory={"cpu": 60_000}, dtype=torch.float32,
                 offload_folder=os.path.join(_TMP, "offload")).eval()
    where = {L: next(mixer.experts.parameters()).device.type for L, mixer in mixers(off).items()}
    assert where == {1: "cpu", 3: "meta", 5: "meta"}, (where, off.hf_device_map)
    off_plain = [logits(off, ids) for ids in batches]
    assert max(rel(a, b) for a, b in zip(off_plain, plain)) < 1e-5, "the dispatched load is not the same model"
    tracker_off = R.REAPSaliencyTracker(off, top_k=TOP_K, verbose=False)
    assert all(torch.equal(a, logits(off, ids)) for a, ids in zip(off_plain, batches)), "the observer changed the output"
    for L in MOE:
        assert torch.allclose(tracker_off.saliency[L], tracker.saliency[L], rtol=1e-6, atol=1e-12), L
        assert torch.equal(tracker_off.routed_tokens[L], tracker.routed_tokens[L])
    tracker_off.remove()
    assert all(next(mixer.experts.parameters()).device.type == where[L] for L, mixer in mixers(off).items())
    return sorted(set(off.hf_device_map.values()))


def assert_pruned(model, source):
    for (L, mixer), src_mixer in zip(mixers(model).items(), mixers(source).values()):
        assert tuple(mixer.gate.weight.shape) == (KEEP, H) and tuple(mixer.gate.e_score_correction_bias.shape) == (KEEP,)
        assert mixer.gate.n_routed_experts == KEEP and mixer.n_routed_experts == KEEP and n_experts(mixer) == KEEP, L
        assert getattr(mixer.experts, "num_experts", KEEP) == KEEP
        assert all(torch.equal(a, b) for a, b in zip(mixer.shared_experts.parameters(), src_mixer.shared_experts.parameters()))
    for blk, src_blk in zip(model.base_model.layers, source.base_model.layers):
        if not hasattr(blk.mixer, "experts"):  # Mamba2 / attention layers: untouched
            assert all(torch.equal(a, b) for a, b in zip(blk.parameters(), src_blk.parameters()))


def check_prune_exact(model, tracker, batches, gen):
    """Pruned vs the original with the pruned experts masked out of the routing, for two survivor sets: the
    tracker's top-K, and the K LEAST salient experts — that one drops the experts these inputs use most, so the
    output must move and a wrong row would show. Then an input whose routing stays inside the survivors: pruned
    == the unmasked original. Returns (max rel err vs masked, rel change when the busiest experts go, rel err on
    the inside-routing input). The router computes in float32 whatever the model dtype (stock code), so the
    tolerance is float32 rounding."""
    top = tracker.survivors_per_layer(KEEP)
    least = {L: sorted(tracker.saliency[L].topk(KEEP, largest=False).indices.tolist()) for L in MOE}
    assert all(top[L] != least[L] for L in MOE)
    err_masked = 0.0
    for survivors in (top, least):
        masked = copy.deepcopy(model)
        with torch.no_grad():
            for L, mixer in mixers(masked).items():
                gone = torch.ones(E, dtype=torch.bool)
                gone[survivors[L]] = False
                mixer.gate.e_score_correction_bias[gone] = float("-inf")  # never among the top-k again
        pruned = copy.deepcopy(model)
        R.prune_model(pruned, survivors)
        assert_pruned(pruned, model)
        err_masked = max([err_masked] + [rel(logits(pruned, ids), logits(masked, ids)) for ids in batches])
        changed = max(rel(logits(pruned, ids), logits(model, ids)) for ids in batches)
    assert err_masked < 1e-5, err_masked
    assert changed > 1e-3, f"dropping the {E - KEEP} most salient experts changed nothing ({changed}) — no power"

    probe = torch.randint(3, 64, (1, 4), generator=gen)  # 4 tokens x top-2 -> at most 8 experts per layer
    used, hooks = {}, []
    for L, mixer in mixers(model).items():
        route = mixer.route_tokens_to_experts
        hooks.append((mixer, route))
        mixer.route_tokens_to_experts = (
            lambda logit, L=L, route=route: (lambda out: (used.__setitem__(L, set(out[0].flatten().tolist())), out)[1])(route(logit)))
    probe_ref = logits(model, probe)
    for mixer, _ in hooks:
        del mixer.route_tokens_to_experts
    inside = {L: sorted(used[L] | set([e for e in range(E) if e not in used[L]][:KEEP - len(used[L])])) for L in MOE}
    assert all(len(s) == KEEP and used[L] <= set(s) for L, s in inside.items())
    pruned_in = copy.deepcopy(model)
    R.prune_model(pruned_in, inside)
    err_inside = rel(logits(pruned_in, probe), probe_ref)
    assert err_inside < 1e-5, err_inside
    return err_masked, changed, err_inside


def expected_prune(src_raw, survivors):
    """What a correct prune of the source holds: the survivors' per-expert keys renumbered 0..K-1, router
    tensors row-selected, every other tensor as it is."""
    want = {}
    for key, t in src_raw.items():
        mk = MOE_KEY.match(key)
        if not mk:
            want[key] = t
        elif mk.group("expert") is None:
            want[key] = t.index_select(0, torch.tensor(survivors[int(mk.group("layer"))]))
        elif int(mk.group("expert")) in survivors[int(mk.group("layer"))]:
            new = survivors[int(mk.group("layer"))].index(int(mk.group("expert")))
            want[f"{mk.group('owner')}.experts.{new}.{mk.group('rest')}"] = t
    return want


def check_saved(path, src_raw, survivors, bias_dtype):
    """Every tensor of a pruned save against the source. `bias_dtype`: the stock class pins
    e_score_correction_bias to float32 in memory, so save_pretrained writes it as F32 (value-exact) even from
    a BF16 checkpoint; the stream stage keeps the source dtype."""
    out, want = raw_tensors(path), expected_prune(src_raw, survivors)
    assert out.keys() == want.keys(), sorted(set(out) ^ set(want))[:6]
    n_moe = 0
    for key, t in want.items():
        if MOE_KEY.match(key):
            n_moe += 1
        if key.endswith(BIAS):
            assert out[key].dtype == bias_dtype and torch.equal(out[key].float(), t.float()), key
        else:
            assert out[key].dtype == t.dtype and out[key].shape == t.shape and torch.equal(out[key], t), key
    return len(out) - n_moe, n_moe


CHILD = r"""
import json, sys, torch
from transformers import AutoConfig, AutoModelForCausalLM
path, ids, remote = sys.argv[1], torch.tensor(json.loads(sys.argv[2])), sys.argv[3] == "remote"
cfg = AutoConfig.from_pretrained(path, trust_remote_code=remote)
model, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, output_loading_info=True,
                                                   trust_remote_code=remote)
assert not [m for m in sys.modules if m == "run_reap" or m.endswith("_unfused_experts")], "a patch was imported"
mixer = model.base_model.layers[1].mixer
n = len(mixer.experts) if isinstance(mixer.experts, torch.nn.ModuleList) else mixer.experts.up_proj.shape[0]
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False).logits
print(json.dumps({"cls": type(model).__name__, "module": type(model).__module__,
                  "n_routed_experts": cfg.n_routed_experts, "top_k": cfg.num_experts_per_tok, "experts": n,
                  "gate": list(mixer.gate.weight.shape), "problems": {k: len(v) for k, v in info.items() if v},
                  "logits": out.flatten().tolist()}))
"""


def fresh_reload(path, ids, remote):
    child = subprocess.run([sys.executable, "-c", CHILD, path, json.dumps(ids.tolist()), "remote" if remote else "native"],
                           capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stderr[-2000:]
    got = json.loads(child.stdout.strip().splitlines()[-1])
    assert (got["n_routed_experts"], got["top_k"], got["experts"]) == (KEEP, TOP_K, KEEP), got
    assert got["gate"] == [KEEP, H] and not got["problems"], got["problems"]
    return got


def run_cli(*argv):
    """run_reap.main() in-process; returns (exit code or the exception raised, captured stdout)."""
    buf, old_argv, code = io.StringIO(), sys.argv, 0
    sys.argv = ["run_reap.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            R.main()
    except SystemExit as e:
        code = e.code
    except Exception as e:  # noqa: BLE001 — handed back to the caller's assert
        code = e
    finally:
        sys.argv = old_argv
    return code, buf.getvalue()


def add_cli_inputs(src):
    """A tokenizer in the checkpoint dir and a 6-row local dataset: all the command line needs."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<bos>": 1, "<unk>": 2, **{f"w{i}": 3 + i for i in range(50)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
                                         bos_token="<bos>").save_pretrained(src)
    calib = os.path.join(_TMP, "calib")
    if not os.path.isdir(calib):
        os.makedirs(calib)
        with open(os.path.join(calib, "train.jsonl"), "w") as f:
            for i in range(6):
                f.write(json.dumps({"text": " ".join(f"w{(i * 7 + j * 3) % 50}" for j in range(10 + i))}) + "\n")
    return ["--model", src, "--keep-experts", str(KEEP), "--dataset", calib, "--num-samples", "6", "--max-length", "16"]


NONE = os.path.join(_TMP, "never-written")


def check_preflight(common, save_mode):
    code, text = run_cli(*common, "--save-path", NONE, "--preflight")
    assert code == 0 and f"num_experts={E}, top_k={TOP_K}" in text and "Preflight: OK" in text, (code, text)
    assert f"Layout:   {len(MOE)} MoE layers" in text and "per-expert keys" in text and f"layers {MOE}" in text, text
    assert f"Expected: {len(MOE)} MoE layers of {len(PATTERN)}" in text and "— match" in text, text
    assert f"Save mode: {save_mode}" in text and not os.path.exists(NONE), text


def read_report(out, observed=True):
    report = json.load(open(os.path.join(out, "reap_report.json")))
    survivors = {int(L): s for L, s in report["survivors_per_layer"].items()}
    assert sorted(survivors) == MOE and all(len(s) == KEEP for s in survivors.values()), survivors
    if observed:
        assert report["samples_observed"] == 6
        assert all(len(report["saliency_per_layer"][str(L)]) == E and sum(report["routed_tokens_per_layer"][str(L)]) > 0
                   for L in MOE)
    return report, survivors


def check_cli(src, src_raw, loader):
    """A built-in class from the command line: --preflight, observe + reload save, --survivors-from + stream
    save. Returns the number of tensors compared."""
    common = add_cli_inputs(src)
    check_preflight(common, "reload")
    out_reload, out_stream = os.path.join(_TMP, "cli-reload"), os.path.join(_TMP, "cli-stream")
    code, text = run_cli(*common, "--save-path", out_reload, "--save-mode", "reload")
    assert code == 0 and "observation done: 6/6 samples" in text and "stage=saved" in text, (code, text)
    assert f"{len(MOE)} fused-stack" in text, text
    report, cli_survivors = read_report(out_reload)
    # the reload save was checked against the source headers: nothing lost, the float32-pinned bias reported
    bias_keys = sorted(k for k in src_raw if k.endswith(BIAS))
    assert report["stage"] == "saved" and report["reload_layout_check"] == {
        "tensors": len(expected_prune(src_raw, cli_survivors)), "added": [],
        "dtype_changes": {k: ["BF16", "F32"] for k in bias_keys}}, report["reload_layout_check"]
    code, text = run_cli(*common, "--save-path", out_stream, "--save-mode", "stream",
                         "--survivors-from", os.path.join(out_reload, "reap_report.json"))
    assert code == 0 and "observation skipped" in text and "stage=saved" in text, (code, text)
    check_saved(out_reload, src_raw, cli_survivors, torch.float32)
    n_other, n_moe = check_saved(out_stream, src_raw, cli_survivors, torch.bfloat16)
    final = loader(out_stream, dtype=torch.float32).eval()
    assert R.read_expert_counts(final.config) == (KEEP, TOP_K) and all(n_experts(m) == KEEP for m in mixers(final).values())
    assert os.path.exists(os.path.join(out_stream, "tokenizer.json"))
    return n_other + n_moe


def check_cli_remote(src, src_raw):
    """A remote-code checkpoint from the command line: --preflight; the reload stage is refused up front;
    observe + stream save (what `auto` picks); resume from the report. Returns (output dir, tensors compared)."""
    common = add_cli_inputs(src) + ["--attn-implementation", "eager"]
    check_preflight(common, "stream")
    code, text = run_cli(*common, "--save-path", NONE, "--save-mode", "reload")
    assert isinstance(code, ValueError) and "auto_map" in str(code) and "--save-mode stream" in str(code), (code, text)
    assert not os.path.exists(NONE), "a refused run wrote files"
    out, out_again = os.path.join(_TMP, "remote-cli"), os.path.join(_TMP, "remote-cli-resumed")
    code, text = run_cli(*common, "--save-path", out)
    assert code == 0 and "observation done: 6/6 samples" in text and "stage=saved" in text, (code, text)
    assert f"{len(MOE)} per-expert with captured routing" in text and "[save/stream]" in text and "remote code" in text, text
    report, cli_survivors = read_report(out)
    assert report["stage"] == "saved" and report["save_mode"] == "stream"
    n_other, n_moe = check_saved(out, src_raw, cli_survivors, torch.bfloat16)
    code, text = run_cli(*common, "--save-path", out_again, "--survivors-from", os.path.join(out, "reap_report.json"))
    assert code == 0 and "observation skipped" in text and "stage=saved" in text, (code, text)
    a, b = raw_tensors(out), raw_tensors(out_again)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
    for f in CODE + ("tokenizer.json",):
        assert os.path.exists(os.path.join(out, f)), f
    return out, n_other + n_moe


# =============================================================================
# native class (transformers' own NemotronHForCausalLM): fused in memory
# =============================================================================
cfg = NemotronHConfig(**TINY)
torch.manual_seed(0)
seed_model = AutoModelForCausalLM.from_config(cfg).eval()
randomize(seed_model, 1)
SRC = os.path.join(_TMP, "src")
seed_model.to(torch.bfloat16).save_pretrained(SRC)  # BF16 on disk, like the real checkpoint
for extra_file in ("chat_template.jinja", "processor_config.json"):
    with open(os.path.join(SRC, extra_file), "w") as f:
        f.write("{}" if extra_file.endswith(".json") else "{{ messages }}")
del seed_model
src_raw = raw_tensors(SRC)
assert {t.dtype for t in src_raw.values()} == {torch.bfloat16}


def native(path, **kw):
    return AutoModelForCausalLM.from_pretrained(path, **kw)


base = native(SRC, dtype=torch.float32).eval()  # exact upcast of the BF16 weights
gen = torch.Generator().manual_seed(2)
samples = [torch.randint(3, 64, (1, n), generator=gen) for n in (12, 9, 14, 7)]
samples_b = [torch.randint(3, 64, (1, n), generator=gen) for n in (12, 10, 13)]
plain = [logits(base, ids) for ids in samples]

# [1] layer discovery ----------------------------------------------------------
assert (type(base).__name__, type(base).__module__) == ("NemotronHForCausalLM", "transformers.models.nemotron_h.modeling_nemotron_h")
assert cfg.layers_block_type == ["mamba", "moe", "attention", "moe", "mamba", "moe"], cfg.layers_block_type
kinds = [type(blk.mixer).__name__ for blk in base.base_model.layers]
blocks = R.discover_moe_blocks(base)
assert sorted(blocks) == MOE, sorted(blocks)
for L, blk in enumerate(base.base_model.layers):
    if L not in MOE:
        assert not hasattr(blk.mixer, "experts") and not hasattr(blk.mixer, "gate"), (L, kinds[L])
        continue
    b, mixer = blocks[L], blk.mixer
    assert b.owner is mixer and b.router is mixer.gate and b.experts is mixer.experts and b.fused and b.num_experts == E
    assert b.name == f"model.layers.{L}.mixer" and (type(mixer.gate).__name__, type(mixer.experts).__name__) == (
        "NemotronHTopkRouter", "NemotronHExperts")
    assert tuple(mixer.experts.up_proj.shape) == (E, I, H) and tuple(mixer.experts.down_proj.shape) == (E, H, I)
    assert tuple(mixer.gate.weight.shape) == (E, H) and tuple(mixer.gate.e_score_correction_bias.shape) == (E,)
    assert "e_score_correction_bias" in dict(mixer.gate.named_buffers()) and hasattr(mixer, "shared_experts")
# on disk: per-expert keys under `backbone.` (the class's own conversion mapping), no fused stack
disk_moe = [k for k in src_raw if MOE_KEY.match(k)]
assert len(disk_moe) == len(MOE) * (2 + 2 * E) and not [k for k in src_raw if k.endswith("experts.up_proj")]
assert tuple(src_raw["backbone.layers.1.mixer.experts.0.up_proj.weight"].shape) == (I, H)
assert tuple(src_raw["backbone.layers.1.mixer.experts.15.down_proj.weight"].shape) == (H, I)
print(f"[1] discovery (native): mixers {kinds} -> MoE blocks on layers {MOE} only; fused in memory "
      f"(experts.up_proj [{E}, {I}, {H}], .down_proj [{E}, {H}, {I}]), per-expert keys on disk "
      f"({2 * E} per layer + gate.weight + gate.e_score_correction_bias)")

# [2] config helpers -------------------------------------------------------------
assert R.pick_model_class(cfg) is AutoModelForCausalLM and R.read_expert_counts(cfg) == (E, TOP_K)
assert R.expected_moe_layers(cfg) == MOE
assert R.expected_moe_layers(SimpleNamespace(hybrid_override_pattern="MEMEM*EM", num_hidden_layers=8)) == [1, 3, 6]
cfg_copy = copy.deepcopy(cfg)
assert R.set_expert_counts(cfg_copy, KEEP) == [("top", "n_routed_experts")]
assert json.loads(cfg_copy.to_json_string())["n_routed_experts"] == KEEP and cfg_copy.num_experts_per_tok == TOP_K
# the Omni wrapper config: MoE fields under llm_config, a vision_config, an auto_map without an image-text loader
omni_cfg = SimpleNamespace(llm_config=cfg_copy, vision_config=SimpleNamespace(), sound_config=SimpleNamespace(),
                           auto_map={"AutoConfig": "configuration.C", "AutoModel": "modeling.M",
                                     "AutoModelForCausalLM": "modeling.M"})
assert R.pick_model_class(omni_cfg) is AutoModelForCausalLM, "the Omni wrapper registers no image-text loader"
assert R._text_config(omni_cfg) is cfg_copy and R.read_expert_counts(omni_cfg) == (KEEP, TOP_K)
assert R.expected_moe_layers(omni_cfg) == MOE and R.set_expert_counts(omni_cfg, KEEP - 1) == [("text", "n_routed_experts")]
print(f"[2] config: read_expert_counts -> ({E}, {TOP_K}) via n_routed_experts, expected MoE layers {MOE} from "
      f"layers_block_type (and from a bare hybrid_override_pattern), count written to n_routed_experts; "
      f"Omni-style config -> AutoModelForCausalLM, counts under llm_config")

# [3] saliency vs the token-by-token reference -----------------------------------
tracker, worst, n_pairs = check_saliency(base, samples)
survivors = tracker.survivors_per_layer(KEEP)
assert sorted(survivors) == MOE and all(len(s) == KEEP and s == sorted(s) for s in survivors.values())
print(f"[3] saliency (native, fused stacks): layers {MOE} x [{E}] float64, equals the reference with re-derived "
      f"routing (max rel err {worst:.1e}), {n_pairs} routed (token, slot) pairs per layer, model output "
      f"bit-identical; survivors layer 1 = {survivors[1]}")

# [4] accelerate dispatch with disk offload ---------------------------------------
devices = check_offload(native, SRC, tracker, samples, plain)
print(f"[4] offload (native): device_map {devices} — layer 1 resident, layers 3 and 5 on `meta` outside forward; "
      f"saliency == in-RAM saliency")

# [5] prune exactness --------------------------------------------------------------
err_masked, changed, err_inside = check_prune_exact(base, tracker, samples + samples_b, gen)
print(f"[5] prune {E}->{KEEP} (native): pruned == original with the pruned experts masked out of the routing, "
      f"for the top-{KEEP} survivors and for the {KEEP} least salient (max rel err {err_masked:.1e} over "
      f"{len(samples + samples_b)} inputs; dropping the busiest experts moves the output by {changed:.1e}); "
      f"routing inside the survivors -> pruned == original (rel err {err_inside:.1e}); Mamba2 / attention / "
      f"shared_experts untouched")

# [6] in-memory save stage, reloaded by the stock class in a fresh process --------
MEM = os.path.join(_TMP, "pruned-reload")
m = native(SRC, dtype=torch.bfloat16).eval()  # the reload save stage of run_reap.main
R.prune_model(m, survivors)
assert R.set_expert_counts(m.config, KEEP) == [("top", "n_routed_experts")]
m.save_pretrained(MEM)
del m
pruned = native(MEM, dtype=torch.float32).eval()
got = fresh_reload(MEM, samples[0], remote=False)
assert (got["cls"], got["module"]) == ("NemotronHForCausalLM", "transformers.models.nemotron_h.modeling_nemotron_h")
assert torch.allclose(torch.tensor(got["logits"]), logits(pruned, samples[0]).flatten(), rtol=1e-4, atol=1e-6)
assert R.read_expert_counts(AutoConfig.from_pretrained(MEM)) == (KEEP, TOP_K)
print(f"[6] reload (native): fresh process, stock {got['module']}.{got['cls']} via AutoModelForCausalLM, no "
      f"run_reap / patch imported, no missing / unexpected / mismatched keys, n_routed_experts={got['n_routed_experts']} "
      f"num_experts_per_tok={got['top_k']}, logits match")

# [7] non-MoE tensors bit-identical, MoE tensors = the survivors' -------------------
n_other, n_moe = check_saved(MEM, src_raw, survivors, torch.float32)
groups = {name: sum(bool(re.match(pat, k)) for k in src_raw) for name, pat in (
    ("Mamba2", r"backbone\.layers\.(0|4)\.mixer\."), ("attention", r"backbone\.layers\.2\.mixer\."),
    ("shared_experts", r".*\.mixer\.shared_experts\."), ("block norms", r"backbone\.layers\.\d+\.norm\."),
    ("embedding / norm_f / lm_head", r"(backbone\.embedding\.|backbone\.norm_f\.|lm_head\.)"))}
assert all(groups.values()) and sum(groups.values()) == n_other, (groups, n_other)
assert n_moe == len(MOE) * (2 + 2 * KEEP)
print(f"[7] in-memory save vs source: {n_other} non-MoE tensors bit-identical ({groups}), {n_moe} MoE tensors == the "
      f"survivors' (per-expert keys renumbered 0..{KEEP - 1}, router rows); BF16 kept except "
      f"e_score_correction_bias, which the stock class pins to float32 (value-exact)")

# [8] stream stage == in-memory stage ------------------------------------------------
STREAM = os.path.join(_TMP, "pruned-stream")
info = R.stream_prune_checkpoint(SRC, STREAM, survivors, E, max_shard_bytes=4096)
assert info["shards"] > 1 and info["config_levels_written"] == [("top", "n_routed_experts")], info
assert {"chat_template.jinja", "processor_config.json"} <= set(info["files_copied"])
assert check_saved(STREAM, src_raw, survivors, torch.bfloat16) == (n_other, n_moe)  # every dtype as in the source
mem_raw, stream_raw = raw_tensors(MEM), raw_tensors(STREAM)
assert mem_raw.keys() == stream_raw.keys()
for k in mem_raw:
    same_dtype = mem_raw[k].dtype == stream_raw[k].dtype
    assert torch.equal(mem_raw[k].float(), stream_raw[k].float()) and (same_dtype or k.endswith(BIAS)), k
streamed = native(STREAM, dtype=torch.float32).eval()
assert R.read_expert_counts(streamed.config) == (KEEP, TOP_K)
sa, sb = pruned.state_dict(), streamed.state_dict()
assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
assert all(float((logits(pruned, ids) - logits(streamed, ids)).abs().max()) == 0.0 for ids in samples)
for bad_survivors, needle in (({L: survivors[L] for L in MOE[:-1]}, "have no survivors"),
                              ({**survivors, 0: survivors[1]}, "sliced no router"),      # layer 0 is Mamba2
                              ({**survivors, 2: survivors[1]}, "sliced no router")):     # layer 2 is attention
    try:
        R.stream_prune_checkpoint(SRC, os.path.join(_TMP, "bad"), bad_survivors, E)
        raise AssertionError(f"stream prune accepted a wrong layer set ({needle})")
    except RuntimeError as e:
        assert needle in str(e), e
    assert not os.path.exists(os.path.join(_TMP, "bad")), "a refused stream prune wrote files"
print(f"[8] stream vs in-memory ({info['shards']} shards): {len(mem_raw)} tensors value-equal (dtype too, bar the "
      f"float32-pinned bias), loaded state dicts equal, logits Δ = 0; survivors for a Mamba2 / attention layer or "
      f"a missing MoE layer -> RuntimeError before any write")

# [9] header-only scan; the Omni wrapper's on-disk layout -----------------------------
scan = R.scan_checkpoint_layout(SRC, E)
assert sorted(scan) == MOE and all(c == {"gate": 2, "experts": 2 * E, "owner": f"backbone.layers.{L}.mixer", "fused": False,
                                         "side": []} for L, c in scan.items()), scan
broken = {k: v for k, v in src_raw.items() if k != "backbone.layers.3.mixer.experts.7.up_proj.weight"}
os.makedirs(os.path.join(_TMP, "broken"))
save_file(broken, os.path.join(_TMP, "broken", "model.safetensors"))
for path, n in ((SRC, E + 1), (os.path.join(_TMP, "broken"), E)):
    try:
        R.scan_checkpoint_layout(path, n)
        raise AssertionError("scan accepted a wrong expert count / a missing per-expert key")
    except RuntimeError:
        pass
OMNI, OMNI_OUT = os.path.join(_TMP, "omni-src"), os.path.join(_TMP, "omni-pruned")
os.makedirs(OMNI)
towers = {"vision_model.radio_model.model.blocks.0.attn.qkv.weight": torch.randn(6, 4).to(torch.bfloat16),
          "vision_model.radio_model.summary_idxs": torch.arange(3),
          "mlp1.1.weight": torch.randn(4, 4).to(torch.bfloat16),
          "sound_encoder.encoder.layers.0.conv.norm.num_batches_tracked": torch.tensor(7),
          "sound_encoder.encoder.layers.1.self_attn.linear_q.weight": torch.randn(4, 4).to(torch.bfloat16),
          "sound_projection.layers.0.weight": torch.randn(4, 4).to(torch.bfloat16)}
save_file({**{f"language_model.{k}": v for k, v in src_raw.items()}, **towers}, os.path.join(OMNI, "model.safetensors"))
llm = json.load(open(os.path.join(SRC, "config.json")))
llm["auto_map"] = {"AutoConfig": "configuration_nemotron_h.NemotronHConfig",  # as in the real llm_config
                   "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM"}
with open(os.path.join(OMNI, "config.json"), "w") as f:
    json.dump({"model_type": "NemotronH_Nano_Omni_Reasoning_V3", "llm_config": llm, "vision_config": {"hidden_size": 4},
               "sound_config": {"hidden_size": 4},
               "auto_map": {"AutoConfig": "configuration.C", "AutoModel": "modeling.M",
                            "AutoModelForCausalLM": "modeling.M"}}, f)
# The wrapper's remote code, in miniature: a config class that nests the language model's config under
# `llm_config` the way the real one does, and a model file that must never be imported — the real wrapper
# builds a vision tower from code in another hub repo.
OMNI_CODE = {
    "configuration.py": (
        "from transformers import PreTrainedConfig\n"
        "from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig\n\n\n"
        "class C(PreTrainedConfig):\n"
        "    model_type = 'NemotronH_Nano_Omni_Reasoning_V3'\n\n"
        "    def __init__(self, llm_config=None, vision_config=None, sound_config=None, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.llm_config = NemotronHConfig.from_dict(llm_config or {})\n"
        "        self.vision_config = vision_config\n"
        "        self.sound_config = sound_config\n"),
    "modeling.py": "raise ImportError('the wrapper class must not be imported for a text-only observation')\n",
    "chat_template.jinja": "{{ messages }}\n",
}
for side, text in OMNI_CODE.items():
    with open(os.path.join(OMNI, side), "w") as f:
        f.write(text)
oscan = R.scan_checkpoint_layout(OMNI, E)
assert sorted(oscan) == MOE and oscan[1]["owner"] == "language_model.backbone.layers.1.mixer" and not oscan[1]["fused"]
oinfo = R.stream_prune_checkpoint(OMNI, OMNI_OUT, survivors, E)
assert oinfo["config_levels_written"] == [("llm", "n_routed_experts")], oinfo
assert oinfo["files_copied"] == ["chat_template.jinja", "configuration.py", "modeling.py"], oinfo["files_copied"]
ocfg = json.load(open(os.path.join(OMNI_OUT, "config.json")))
assert ocfg["llm_config"]["n_routed_experts"] == KEEP and ocfg["llm_config"]["num_experts_per_tok"] == TOP_K
assert {k: v for k, v in ocfg.items() if k != "llm_config"} == {
    k: v for k, v in json.load(open(os.path.join(OMNI, "config.json"))).items() if k != "llm_config"}
oraw = raw_tensors(OMNI_OUT)
for k, t in towers.items():
    assert oraw[k].dtype == t.dtype and oraw[k].shape == t.shape and torch.equal(oraw[k], t), k
lm_part = {k[len("language_model."):]: v for k, v in oraw.items() if k.startswith("language_model.")}
assert len(lm_part) + len(towers) == len(oraw) and lm_part.keys() == stream_raw.keys()
assert all(torch.equal(lm_part[k], stream_raw[k]) and lm_part[k].dtype == stream_raw[k].dtype for k in lm_part)
print(f"[9] scan: layers {MOE} x (2 router tensors + {2 * E} per-expert keys); a missing per-expert key or a wrong "
      f"count -> RuntimeError. Omni layout (language_model.backbone.*, llm_config, vision / sound tensors): stream "
      f"prune == the plain one under the prefix, {len(towers)} tower tensors bit-identical (int64 buffers too), "
      f"count written at {oinfo['config_levels_written']}, remote-code files copied")


# [10] a wrapper whose forward needs images ------------------------------------------
class OmniLike(torch.nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.language_model = lm

    def forward(self, pixel_values, input_ids=None, attention_mask=None, image_flags=None):
        raise AssertionError("the text-only observation pass must not call the wrapper's forward")


class NoTextPath(torch.nn.Module):
    def forward(self, pixel_values, input_ids=None):
        return pixel_values


wrapper = OmniLike(base)
assert R.text_forward_module(base) is base and R.text_forward_module(wrapper) is base
wblocks = R.discover_moe_blocks(wrapper)
assert sorted(wblocks) == MOE and wblocks[1].name == "language_model.model.layers.1.mixer"
try:
    R.text_forward_module(NoTextPath())
    raise AssertionError("a model with no text-only path was accepted")
except RuntimeError as e:
    assert "pixel_values" in str(e), e
wtracker = R.REAPSaliencyTracker(wrapper, top_k=TOP_K, verbose=False)
for ids in samples:
    logits(R.text_forward_module(wrapper), ids)
assert all(torch.equal(wtracker.saliency[L], tracker.saliency[L]) for L in MOE)
wtracker.remove()
print("[10] wrapper whose forward requires pixel_values: text_forward_module -> its language_model, the MoE "
      "blocks are found under it and observed through it; no text path at all -> RuntimeError")

# [11] the command line, end to end (native) ------------------------------------------
n_cli = check_cli(SRC, src_raw, native)
# --pack-to: the same 6 samples in one forward each of up to 32 tokens; every MoE layer observed, survivors saved
_out_pack = os.path.join(_TMP, "cli-packed")
code, text = run_cli(*add_cli_inputs(SRC), "--save-path", _out_pack, "--save-mode", "reload", "--pack-to", "32")
assert code == 0 and "packed 6 samples" in text and "stage=saved" in text, (code, text)
_rep, _ = read_report(_out_pack)
assert _rep["packed"]["to"] == 32 and 1 < _rep["packed"]["sequences"] < 6, _rep["packed"]
GROUPED = os.path.join(_TMP, "grouped")
shutil.copytree(SRC, GROUPED)
gcfg = json.load(open(os.path.join(GROUPED, "config.json")))
gcfg["n_group"] = 2
json.dump(gcfg, open(os.path.join(GROUPED, "config.json"), "w"))
code, text = run_cli("--model", GROUPED, "--save-path", NONE, "--keep-experts", str(KEEP), "--preflight")
assert isinstance(code, ValueError) and "n_group=2" in str(code), (code, text)
code, text = run_cli("--model", SRC, "--save-path", NONE, "--keep-experts", "1", "--preflight")
assert isinstance(code, ValueError) and "top_k" in str(code), (code, text)
print(f"[11] command line (native): --preflight OK; observe 6 samples + reload save (shard headers checked "
      f"against the source: nothing lost, the float32-pinned bias reported); --survivors-from + stream save -> "
      f"{n_cli} tensors equal to the reload save and to the source rows; n_group=2 and --keep-experts < top_k "
      f"are refused")


# [12] load and save tripwires ----------------------------------------------------------
def variant(name, tensors):
    """A copy of SRC (config, tokenizer, side files) holding `tensors` instead."""
    path = os.path.join(_TMP, name)
    shutil.copytree(SRC, path, ignore=shutil.ignore_patterns("*.safetensors"))
    save_file(tensors, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    return path


# (a) a checkpoint tensor the class does not use: save_pretrained would drop it without a word
EXTRA = variant("src-extra", {**src_raw, "aux_head.weight": torch.randn(4, H).to(torch.bfloat16)})
extra_raw, out_x = raw_tensors(EXTRA), os.path.join(_TMP, "cli-extra")
common_x = add_cli_inputs(EXTRA)
code, text = run_cli(*common_x, "--save-path", out_x, "--save-mode", "reload")
assert isinstance(code, RuntimeError) and "1 source tensors are missing (e.g. aux_head.weight)" in str(code), (code, text)
assert "--save-mode stream --survivors-from" in str(code) and "not used by the model class" in text, (code, text)
left = sorted(os.listdir(out_x))
assert [f for f in left if f.endswith(".safetensors.unverified")] and not [f for f in left if f.endswith(".safetensors")], left
report_x, survivors_x = read_report(out_x)
assert report_x["stage"] == "survivors", report_x["stage"]  # never marked saved
code, text = run_cli(*common_x, "--save-path", out_x, "--save-mode", "stream",
                     "--survivors-from", os.path.join(out_x, "reap_report.json"))
assert code == 0 and "observation skipped" in text and "stage=saved" in text, (code, text)
check_saved(out_x, extra_raw, survivors_x, torch.bfloat16)
assert torch.equal(raw_tensors(out_x)["aux_head.weight"], extra_raw["aux_head.weight"])
assert read_report(out_x, observed=False)[0]["stage"] == "saved"
# (b) a weight the checkpoint does not supply: the class would initialise it and carry on
out_m = os.path.join(_TMP, "cli-missing")
common_m = add_cli_inputs(variant("src-missing", {k: v for k, v in src_raw.items() if k != "backbone.norm_f.weight"}))
code, text = run_cli(*common_m, "--save-path", out_m, "--save-mode", "reload")
assert isinstance(code, RuntimeError) and "randomly initialised" in str(code) and "norm_f.weight" in str(code), (code, text)
assert "--allow-missing-keys" in str(code) and not os.path.exists(out_m), (code, text)
code, text = run_cli(*common_m, "--save-path", out_m, "--save-mode", "reload", "--allow-missing-keys")
assert code == 0 and "WARN: 1 weights were not taken from the checkpoint" in text and "stage=saved" in text, (code, text)
assert read_report(out_m)[0]["reload_layout_check"]["added"] == ["backbone.norm_f.weight"]
# (c) an MoE weight the checkpoint does not supply is never acceptable
common_e = add_cli_inputs(variant("src-no-gate", {k: v for k, v in src_raw.items()
                                                  if k != "backbone.layers.3.mixer.gate.weight"}))
code, text = run_cli(*common_e, "--save-path", NONE, "--save-mode", "reload", "--allow-missing-keys")
assert isinstance(code, RuntimeError) and "MoE weights did not load" in str(code) and not os.path.exists(NONE), (code, text)
print("[12] tripwires: a checkpoint tensor the class does not use -> the reload save fails its header check "
      "(1 source tensor missing, shards renamed *.unverified, report left at stage=survivors) and the stream "
      "stage resumed from that report keeps the tensor bit-identical; a weight the checkpoint lacks -> load "
      "refused, accepted with --allow-missing-keys and then listed as only-in-the-save; a missing MoE weight -> "
      "refused either way")

# =============================================================================
# remote code (the checkpoint's own modeling_nemotron_h.py): per-expert ModuleList
# =============================================================================
REMOTE = os.environ.get("REAP_NEMOTRON_REMOTE_CODE",
                        "/data/models/hf-mattbucci/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ")
CODE = ("configuration_nemotron_h.py", "modeling_nemotron_h.py")
remote_note = f"remote-code steps 13-16 SKIPPED: no {' / '.join(CODE)} under {REMOTE}"
if all(os.path.isfile(os.path.join(REMOTE, f)) for f in CODE):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    RConfig = get_class_from_dynamic_module("configuration_nemotron_h.NemotronHConfig", REMOTE)
    RModel = get_class_from_dynamic_module("modeling_nemotron_h.NemotronHForCausalLM", REMOTE)
    torch.manual_seed(3)
    rseed = RModel(RConfig(**TINY, num_hidden_layers=len(PATTERN))).eval()
    randomize(rseed, 4)
    # The source checkpoint, keyed the way the real one is: the class's own names
    # (`backbone.embeddings.weight`, per-expert `mixer.experts.<i>.*`), written directly, BF16. Not through
    # save_pretrained — step 15 shows what that writes for a remote-code Nemotron-H.
    RSRC = os.path.join(_TMP, "remote-src")
    os.makedirs(RSRC)
    save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() else v.clone()) for k, v in rseed.state_dict().items()},
              os.path.join(RSRC, "model.safetensors"), metadata={"format": "pt"})
    rseed.config.save_pretrained(RSRC)
    del rseed
    rjson = json.load(open(os.path.join(RSRC, "config.json")))
    rjson["auto_map"] = {"AutoConfig": "configuration_nemotron_h.NemotronHConfig",  # as in the real llm_config
                         "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM"}
    json.dump(rjson, open(os.path.join(RSRC, "config.json"), "w"), indent=2)
    for f in CODE:
        shutil.copy2(os.path.join(REMOTE, f), os.path.join(RSRC, f))
    rsrc_raw = raw_tensors(RSRC)
    assert {t.dtype for t in rsrc_raw.values()} == {torch.bfloat16}
    assert "backbone.embeddings.weight" in rsrc_raw and "backbone.layers.1.mixer.experts.0.up_proj.weight" in rsrc_raw

    def remote(path, **kw):
        return AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, **kw)

    def clean(info):
        return not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))

    rbase, rload = remote(RSRC, dtype=torch.float32, output_loading_info=True)
    rbase.eval()
    rplain = [logits(rbase, ids) for ids in samples]

    # [13] discovery + config -------------------------------------------------------
    assert type(rbase).__name__ == "NemotronHForCausalLM" and type(rbase).__module__.startswith("transformers_modules.")
    sd = rbase.state_dict()
    assert clean(rload) and sd.keys() == rsrc_raw.keys() and all(torch.equal(sd[k], rsrc_raw[k].float()) for k in sd), rload
    rcfg = AutoConfig.from_pretrained(RSRC, trust_remote_code=True)
    assert type(rcfg).__module__.startswith("transformers_modules.") and rcfg.hybrid_override_pattern == PATTERN
    assert R.uses_remote_code(rcfg) and not R.uses_remote_code(cfg)
    assert R.uses_remote_code(SimpleNamespace(llm_config=rcfg)), "auto_map at the text level counts too"
    assert R.pick_model_class(rcfg) is AutoModelForCausalLM and R.read_expert_counts(rcfg) == (E, TOP_K)
    assert R.expected_moe_layers(rcfg) == MOE
    rkinds = [type(blk.mixer).__name__ for blk in rbase.base_model.layers]
    rblocks = R.discover_moe_blocks(rbase)
    assert sorted(rblocks) == MOE, sorted(rblocks)
    for L, b in rblocks.items():
        mixer = rbase.base_model.layers[L].mixer
        assert b.owner is mixer and not b.fused and b.num_experts == E and b.name == f"backbone.layers.{L}.mixer"
        assert isinstance(mixer.experts, torch.nn.ModuleList) and len(mixer.experts) == E
        assert tuple(mixer.experts[0].up_proj.weight.shape) == (I, H) and callable(mixer.route_tokens_to_experts)
    assert len([k for k in rsrc_raw if MOE_KEY.match(k)]) == len(MOE) * (2 + 2 * E)
    assert all(not hasattr(blk.mixer, "experts") for L, blk in enumerate(rbase.base_model.layers) if L not in MOE)
    print(f"[13] discovery (remote code, {type(rbase).__module__.rsplit('.', 1)[-1]}): the class-named keys load "
          f"with no missing / unexpected key; mixers {rkinds} -> MoE blocks on layers {MOE} only; per-expert "
          f"ModuleList in memory and on disk")

    # [14] saliency, in RAM and under offload ------------------------------------------
    rtracker, rworst, _ = check_saliency(rbase, samples)
    rsurvivors = rtracker.survivors_per_layer(KEEP)
    rdevices = check_offload(remote, RSRC, rtracker, samples, rplain)
    print(f"[14] saliency (remote code, routing captured from route_tokens_to_experts, rows paired by content): "
          f"equals the reference (max rel err {rworst:.1e}); same under dispatch {rdevices} with layers 3 and 5 "
          f"offloaded")

    # [15] prune exactness; stream save == in-memory prune; what save_pretrained writes -----
    rerr_masked, rchanged, rerr_inside = check_prune_exact(rbase, rtracker, samples + samples_b, gen)
    RSTREAM = os.path.join(_TMP, "remote-stream")
    rinfo = R.stream_prune_checkpoint(RSRC, RSTREAM, rsurvivors, E, max_shard_bytes=4096)
    rn_other, rn_moe = check_saved(RSTREAM, rsrc_raw, rsurvivors, torch.bfloat16)
    assert set(CODE) <= set(rinfo["files_copied"]) and rinfo["config_levels_written"] == [("top", "n_routed_experts")]
    rstreamed, sload = remote(RSTREAM, dtype=torch.float32, output_loading_info=True)
    rstreamed.eval()
    rpruned = copy.deepcopy(rbase)
    R.prune_model(rpruned, rsurvivors)
    sa, sb = rpruned.state_dict(), rstreamed.state_dict()
    assert clean(sload) and sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), sload
    assert all(float((logits(rpruned, ids) - logits(rstreamed, ids)).abs().max()) == 0.0 for ids in samples)
    # Why run_reap refuses the reload stage for remote code: save_pretrained on this class.
    RMEM = os.path.join(_TMP, "remote-save-pretrained")
    m = remote(RSRC, dtype=torch.bfloat16).eval()
    R.prune_model(m, rsurvivors)
    R.set_expert_counts(m.config, KEEP)
    m.save_pretrained(RMEM)
    del m
    want, wrote = R.expected_pruned_layout(RSRC, rsurvivors), raw_tensors(RMEM)
    lost, added = sorted(set(want) - set(wrote)), sorted(set(wrote) - set(want))
    carried = [f for f in CODE if os.path.exists(os.path.join(RMEM, f))]
    try:
        R.verify_saved_layout(RSRC, RMEM, rsurvivors)
        assert not lost, lost
        rekeyed = "save_pretrained kept every key name on this transformers"
    except RuntimeError as e:
        assert lost and lost[0] in str(e), (lost, e)
        rekeyed = (f"save_pretrained re-keys {len(lost)} tensor(s) ({lost[0]} -> {added[0] if added else 'dropped'}), "
                   f"which verify_saved_layout refuses")
    print(f"[15] prune {E}->{KEEP} (remote code): pruned == masked original for both survivor sets (max rel err "
          f"{rerr_masked:.1e}; dropping the busiest experts moves the output by {rchanged:.1e}), routing inside "
          f"the survivors -> == original ({rerr_inside:.1e}); stream save "
          f"({rinfo['shards']} shards) == source rows ({rn_other} non-MoE tensors bit-identical, {rn_moe} MoE) and "
          f"loads, with no missing / unexpected key, to the in-memory prune's state dict (logits Δ = 0). "
          f"Reload stage: {rekeyed}; it carried {len(carried)} of the {len(CODE)} code files")

    # [16] the command line end to end, then a fresh-process reload -----------------------
    rout, rn_cli = check_cli_remote(RSRC, rsrc_raw)
    rgot = fresh_reload(rout, samples[0], remote=True)
    assert rgot["cls"] == "NemotronHForCausalLM" and rgot["module"].startswith("transformers_modules."), rgot["module"]
    rfinal = remote(rout, dtype=torch.float32).eval()
    assert torch.allclose(torch.tensor(rgot["logits"]), logits(rfinal, samples[0]).flatten(), rtol=1e-4, atol=1e-6)
    print(f"[16] command line (remote code, --attn-implementation eager): --preflight OK with save mode stream; "
          f"--save-mode reload refused; observe 6 samples + stream save -> {rn_cli} tensors == source rows, code "
          f"files and tokenizer copied; resuming from the report writes the same tensors; the output reloads in a "
          f"fresh process with trust_remote_code as {rgot['module'].rsplit('.', 1)[-1]}.{rgot['cls']} with "
          f"{rgot['experts']} experts and no missing / unexpected key")
    remote_note = f"remote-code steps 13-16 ran against the code under {REMOTE}"
    # [17] the real Omni config classes; transformers' own class against the checkpoint's code -----
    OMNI_FILES = ("config.json", "configuration.py", "configuration_radio.py")
    if all(os.path.isfile(os.path.join(REMOTE, f)) for f in OMNI_FILES):
        real = json.load(open(os.path.join(REMOTE, "config.json")))
        real.pop("quantization_config", None)
        # the real llm_config's values with only the sizes shrunk (activations, biases, groups, top-k stay)
        small = {k: v for k, v in real["llm_config"].items() if k not in ("layers_block_type", "layer_types")}
        small.update(hidden_size=32, vocab_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                     mamba_num_heads=8, mamba_head_dim=8, ssm_state_size=16, chunk_size=4, intermediate_size=24,
                     # 16: torch's BF16 grouped_mm kernel wants row strides in multiples of 16 bytes
                     moe_intermediate_size=16, moe_shared_expert_intermediate_size=24, n_routed_experts=E,
                     hybrid_override_pattern=real["llm_config"]["hybrid_override_pattern"][:13], num_hidden_layers=13)
        RMOE = [i for i, c in enumerate(small["hybrid_override_pattern"]) if c == "E"]
        real["llm_config"] = small
        ROMNI, ROUT = os.path.join(_TMP, "real-omni-src"), os.path.join(_TMP, "real-omni-pruned")
        os.makedirs(ROMNI)
        json.dump(real, open(os.path.join(ROMNI, "config.json"), "w"), indent=2)
        for f in os.listdir(REMOTE):
            if f.endswith(".py"):
                shutil.copy2(os.path.join(REMOTE, f), os.path.join(ROMNI, f))
        wcfg = AutoConfig.from_pretrained(ROMNI, trust_remote_code=True)
        assert type(wcfg).__module__.startswith("transformers_modules.") and R.read_expert_counts(wcfg) == (E, small["num_experts_per_tok"])
        torch.manual_seed(5)
        rlm = RModel(RConfig(**{k: v for k, v in small.items() if k not in ("auto_map", "model_type", "architectures")})).eval()
        g17 = torch.Generator().manual_seed(6)
        with torch.no_grad():
            for L in RMOE:
                mx = rlm.backbone.layers[L].mixer
                mx.gate.weight.copy_(torch.randn(mx.gate.weight.shape, generator=g17) * 0.5)
                mx.gate.e_score_correction_bias.copy_(torch.randn(E, generator=g17) * 0.3)
                for p in mx.experts.parameters():
                    p.copy_(torch.randn(p.shape, generator=g17) * 0.3)
        rlm.to(torch.bfloat16).float()  # values a BF16 checkpoint can hold
        lm_sd = {f"language_model.{k}": (v.to(torch.bfloat16) if v.is_floating_point() else v.clone())
                 for k, v in rlm.state_dict().items()}
        save_file({**lm_sd, **towers}, os.path.join(ROMNI, "model.safetensors"), metadata={"format": "pt"})
        loader = R.language_model_loader(wcfg, ROMNI)
        assert loader is not None and loader[0] is AutoModelForCausalLM and type(loader[1]) is NemotronHConfig
        nlm, ninfo = loader[0].from_pretrained(ROMNI, config=loader[1], key_mapping=loader[2], dtype=torch.float32,
                                               output_loading_info=True)
        nlm.eval()
        assert not ninfo["missing_keys"] and not ninfo["mismatched_keys"] and sorted(ninfo["unexpected_keys"]) == sorted(towers), ninfo
        assert type(nlm).__module__ == "transformers.models.nemotron_h.modeling_nemotron_h"
        ins17 = [torch.randint(3, 64, (1, n), generator=g17) for n in (13, 9, 11)]
        fwd_err = max(rel(logits(nlm, ids), logits(rlm, ids)) for ids in ins17)
        assert fwd_err < 1e-5, fwd_err
        ta, tb = R.REAPSaliencyTracker(rlm, top_k=wcfg.llm_config.num_experts_per_tok, verbose=False), \
            R.REAPSaliencyTracker(nlm, top_k=wcfg.llm_config.num_experts_per_tok, verbose=False)
        for ids in ins17:
            logits(rlm, ids), logits(nlm, ids)
        ta.remove(), tb.remove()
        assert sorted(ta.saliency) == sorted(tb.saliency) == RMOE
        sal_err = max(rel(tb.saliency[L], ta.saliency[L]) for L in RMOE)
        assert sal_err < 1e-5 and all(torch.equal(ta.routed_tokens[L], tb.routed_tokens[L]) for L in RMOE), sal_err
        common17 = add_cli_inputs(ROMNI)
        code, text = run_cli(*common17, "--save-path", NONE, "--preflight")
        assert code == 0 and "on llm_config alone" in text and "Save mode: stream" in text and "Preflight: OK" in text, (code, text)
        code, text = run_cli(*common17, "--save-path", ROUT)
        assert code == 0 and f"{len(RMOE)} fused-stack" in text and "stage=saved" in text, (code, text)
        assert f"{len(towers)} checkpoint tensors are not used by the model class" in text, text
        rep17 = json.load(open(os.path.join(ROUT, "reap_report.json")))
        surv17 = {int(L): s for L, s in rep17["survivors_per_layer"].items()}
        assert sorted(surv17) == RMOE and "llm_config alone" in rep17["loader"]
        out17, src17 = raw_tensors(ROUT), raw_tensors(ROMNI)
        want17 = {f"language_model.{k}": v for k, v in expected_prune(
            {k[len("language_model."):]: v for k, v in src17.items() if k.startswith("language_model.")}, surv17).items()}
        want17.update(towers)
        assert out17.keys() == want17.keys() and all(torch.equal(out17[k], want17[k]) and out17[k].dtype == want17[k].dtype for k in want17)
        assert json.load(open(os.path.join(ROUT, "config.json")))["llm_config"]["n_routed_experts"] == KEEP
        assert all(open(os.path.join(ROUT, f), "rb").read() == open(os.path.join(REMOTE, f), "rb").read()
                   for f in os.listdir(REMOTE) if f.endswith(".py"))
        assert not [m for m in sys.modules if m.startswith("transformers_modules.") and m.endswith(".modeling")]
        print(f"[17] Omni wrapper with the real config classes ({type(wcfg).__name__}, real llm_config values at "
              f"shrunken sizes, pattern {small['hybrid_override_pattern']}): the language model loads alone through "
              f"transformers' own class (no missing key, only the {len(towers)} tower tensors unused); its logits equal "
              f"the checkpoint's own code on the same weights (max rel err {fwd_err:.1e}) and so does its saliency "
              f"({sal_err:.1e}, same routed-token counts); command line: --preflight OK, observe + stream save -> "
              f"{len(out17)} tensors == source rows, towers and the {sum(f.endswith('.py') for f in os.listdir(REMOTE))} "
              f"code files byte-identical, the wrapper module never imported")
        remote_note += "; step 17 used its Omni config classes"
    else:
        print(f"[17] SKIP — no {' / '.join(OMNI_FILES)} under {REMOTE}")
else:
    print(f"[13-17] SKIP — {remote_note}")

# [18] the Omni wrapper layout from the command line: the language model alone ---------------
ocfg_obj = AutoConfig.from_pretrained(OMNI, trust_remote_code=True)
oloader = R.language_model_loader(ocfg_obj, OMNI)
assert type(ocfg_obj).__name__ == "C" and oloader is not None and type(oloader[1]) is NemotronHConfig
assert not getattr(oloader[1], "auto_map", None) and oloader[2] == {r"^language_model\.": ""}
assert R.language_model_loader(cfg) is None and R.language_model_loader(ocfg_obj, SRC) is None
common18 = add_cli_inputs(OMNI)
check_preflight(common18, "stream")
out18 = os.path.join(_TMP, "omni-cli")
code, text = run_cli(*common18, "--save-path", out18)
assert code == 0 and "on llm_config alone" in text and f"{len(MOE)} fused-stack" in text and "stage=saved" in text, (code, text)
assert f"{len(towers)} checkpoint tensors are not used by the model class" in text and "[save/stream]" in text, text
rep18, surv18 = read_report(out18)
rep_native = json.load(open(os.path.join(_TMP, "cli-reload", "reap_report.json")))  # step 11: the same weights, plain layout
assert rep18["survivors_per_layer"] == rep_native["survivors_per_layer"]
assert all(torch.allclose(torch.tensor(rep18["saliency_per_layer"][str(L)]), torch.tensor(rep_native["saliency_per_layer"][str(L)]),
                          rtol=1e-6) for L in MOE)
raw18 = raw_tensors(out18)
assert all(torch.equal(raw18[k], t) and raw18[k].dtype == t.dtype for k, t in towers.items())
lm18 = {k[len("language_model."):]: v for k, v in raw18.items() if k.startswith("language_model.")}
want18 = expected_prune(src_raw, surv18)
assert len(lm18) + len(towers) == len(raw18) and lm18.keys() == want18.keys()
assert all(torch.equal(lm18[k], want18[k]) and lm18[k].dtype == want18[k].dtype for k in want18)
assert json.load(open(os.path.join(out18, "config.json")))["llm_config"]["n_routed_experts"] == KEEP
assert all(open(os.path.join(out18, f)).read() == text_ for f, text_ in OMNI_CODE.items())
# the pruned language model reloads with stock classes in a fresh process; the wrapper file was never run
CHILD_LM = r"""
import json, sys, torch
from transformers import AutoModelForCausalLM
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
path, ids = sys.argv[1], torch.tensor(json.loads(sys.argv[2]))
llm = {k: v for k, v in json.load(open(path + "/config.json"))["llm_config"].items()
       if k not in ("auto_map", "architectures", "model_type", "transformers_version", "time_step_limit")}  # last: (0, inf), the default
model, info = AutoModelForCausalLM.from_pretrained(path, config=NemotronHConfig.from_dict(llm), dtype=torch.float32,
                                                   key_mapping={r"^language_model\.": ""}, output_loading_info=True)
assert "run_reap" not in sys.modules
with torch.no_grad():
    out = model(input_ids=ids, use_cache=False).logits
print(json.dumps({"experts": model.model.layers[1].mixer.experts.up_proj.shape[0], "missing": len(info["missing_keys"]),
                  "unexpected": sorted(info["unexpected_keys"]), "logits": out.flatten().tolist()}))
"""
child = subprocess.run([sys.executable, "-c", CHILD_LM, out18, json.dumps(samples[0].tolist())],
                       capture_output=True, text=True, timeout=120)
assert child.returncode == 0, child.stderr[-2000:]
got18 = json.loads(child.stdout.strip().splitlines()[-1])
ref18 = native(SRC, dtype=torch.float32).eval()
R.prune_model(ref18, surv18)
assert got18["experts"] == KEEP and got18["missing"] == 0 and got18["unexpected"] == sorted(towers), got18
assert torch.allclose(torch.tensor(got18["logits"]), logits(ref18, samples[0]).flatten(), rtol=1e-4, atol=1e-6)
code, text = run_cli(*common18, "--save-path", NONE, "--whole-model")
assert isinstance(code, ImportError) and "must not be imported" in str(code) and not os.path.exists(NONE), (code, text)
print(f"[18] Omni wrapper layout from the command line: --preflight OK (stream); the language model is observed "
      f"alone through transformers' own class — same survivors and saliency as the plain checkpoint in step 11; "
      f"stream save -> {len(lm18)} language-model tensors == source rows under the prefix, {len(towers)} tower "
      f"tensors and the wrapper's files bit-identical, llm_config.n_routed_experts={KEEP}; the pruned language "
      f"model reloads in a fresh process with stock classes ({KEEP} experts, no missing key); --whole-model is "
      f"the only path that imports the wrapper's code")

shutil.rmtree(_TMP, ignore_errors=True)
print(f"\nALL PASS — run_reap on the Nemotron-H Mamba2-hybrid layout validated in miniature "
      f"(transformers {transformers.__version__}, torch {torch.__version__}); {remote_note}.")
