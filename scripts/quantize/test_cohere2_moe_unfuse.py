#!/usr/bin/env python3
"""Miniature end-to-end run of the Cohere2 MoE (North-Mini-Code) quantization
path — no 57 GiB model load, about a minute.

A tiny random `Cohere2MoeForCausalLM` goes through every step the real recipe
(`quantize_north_mini_code.py`) takes, and each step's output is checked
against what the next step and the serving loader need:

  1. the checkpoint layout transformers writes (per-expert gate/up/down);
  2. the registered calibration module (`patches/cohere2_moe_unfused_experts.py`):
     same forward as the fused module with and without all-expert calibration,
     state dict = checkpoint layout, every expert sees every token;
  3. a plain save of the replaced model reloads into the fused class unchanged;
  4. GPTQ W4A16 through llmcompressor `oneshot` on a FUSED model, as the recipe
     calls it, reaches every expert Linear;
  5. the compressed save (the step the first helper version crashed in) writes
     per-expert `weight_packed` / `weight_scale` / `weight_shape`;
  6. `convert_moe_ct_to_awq.py` turns that into per-expert AWQ tensors whose
     dequantized values equal the weights GPTQ left in the model;
  7. `scripts/eval/check_awq_scales.py --base` accepts the result.

`--layout` picks how the model of steps 4-5 is dispatched:

  plain  everything on the CPU (default)
  disk   CPU only, one MoE layer offloaded to disk — the offload code path
         without a GPU
  gpu    the real run's layout in miniature: one MoE layer on GPU 0, one on
         GPU 1, one offloaded to CPU RAM. Needs CUDA; the recipe runs it as
         its preflight.

Run in an env that has both llmcompressor and a transformers with
Cohere2MoeForCausalLM (here: `quant-cohere2`):

    CUDA_VISIBLE_DEVICES="" python scripts/quantize/test_cohere2_moe_unfuse.py
    CUDA_VISIBLE_DEVICES="" python scripts/quantize/test_cohere2_moe_unfuse.py --layout disk
    CUDA_VISIBLE_DEVICES=0,1 python scripts/quantize/test_cohere2_moe_unfuse.py --layout gpu

Exit 0 = all pass. `--keep <dir>` keeps the intermediate checkpoints.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "patches"))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM, Cohere2MoeConfig, Cohere2MoeForCausalLM  # noqa: E402

from cohere2_moe_unfused_experts import SequentialCohere2MoeExperts  # noqa: E402  (import registers it)

FAILS: list[str] = []
N = 0
# layers (1 dense prefix + 3 MoE), experts, top-k, hidden, expert inter, vocab
L, E, TOPK, H, I, V = 4, 8, 2, 256, 128, 512
PROJ = ("gate", "up", "down")


def check(name: str, cond: bool, detail: str = "") -> None:
    global N
    N += 1
    if not cond:
        FAILS.append(f"{name}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  — {detail}" if detail and not cond else ""), flush=True)


def tensors(d: str) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), "pt") as sf:
                for k in sf.keys():
                    out[k] = sf.get_tensor(k)
    return out


def shape_of(keys) -> dict[str, int]:
    return dict(collections.Counter(re.sub(r"\.\d+\.", ".N.", k) for k in keys))


def device_map_for(layout: str, model) -> dict | None:
    """Layer 0 is the dense prefix; layers 1..3 are MoE."""
    if layout == "plain":
        return None
    main = 0 if layout == "gpu" else "cpu"
    second = (1 if torch.cuda.device_count() > 1 else "cpu") if layout == "gpu" else "disk"
    last = "cpu"   # gpu layout: offloaded to CPU RAM, runs on GPU 0
    dm = {f"model.{n}": main for n, _ in model.model.named_children() if n != "layers"}
    dm.update({"lm_head": main, "model.layers.0": main, "model.layers.1": main,
               "model.layers.2": second, "model.layers.3": last})
    return dm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=("plain", "disk", "gpu"), default="plain")
    ap.add_argument("--keep", help="keep the intermediate checkpoints in this directory")
    args = ap.parse_args()
    if args.layout == "gpu" and not torch.cuda.is_available():
        print("--layout gpu needs CUDA (CUDA_VISIBLE_DEVICES=0,1)")
        return 2
    tmp_ctx = None
    if args.keep:
        os.makedirs(args.keep, exist_ok=True)
        out = args.keep
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="cohere2-unfuse-test-")
        out = tmp_ctx.name
    print(f"layout: {args.layout}")

    cfg = Cohere2MoeConfig(
        hidden_size=H, intermediate_size=I, prefix_dense_intermediate_size=H, num_hidden_layers=L,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, num_experts=E, num_experts_per_tok=TOPK,
        vocab_size=V, sliding_window=32, max_position_embeddings=2048, first_k_dense_replace=1,
        layer_types=["full_attention"] + ["sliding_attention"] * (L - 1),
        bos_token_id=2, eos_token_id=3, pad_token_id=0,
    )
    torch.manual_seed(0)
    fused = Cohere2MoeForCausalLM(cfg).to(torch.float32).eval()
    x = torch.randint(4, V, (2, 48))
    with torch.no_grad():
        ref = fused(x).logits
    n_moe = L - 1
    expert_names = {f"model.layers.{i}.mlp.experts.{e}.{p}_proj" for i in range(1, L) for e in range(E) for p in PROJ}

    print("1. checkpoint layout")
    a = os.path.join(out, "A-fp")
    fused.save_pretrained(a)
    ta = tensors(a)
    check("experts are stored per expert, gate/up/down separate",
          {k[:-len(".weight")] for k in ta if ".mlp.experts." in k} == expert_names,
          str(shape_of(k for k in ta if ".experts." in k)))
    check("no fused 3-D tensor on disk", not any(k.endswith(("experts.gate_up_proj", "experts.down_proj")) for k in ta))

    print("2. the calibration module")
    from llmcompressor.modeling.moe_context import moe_calibration_context

    m = AutoModelForCausalLM.from_pretrained(a, dtype=torch.float32).eval()
    fused_gate_up = m.model.layers[1].mlp.experts.gate_up_proj.detach().clone()
    with moe_calibration_context(m, calibrate_all_experts=True):
        experts = [m.model.layers[i].mlp.experts for i in range(1, L)]
        check("the context replaces every MoE layer's experts",
              all(isinstance(ex, SequentialCohere2MoeExperts) for ex in experts))
        seen = collections.Counter()
        hooks = [getattr(experts[0], str(e)).gate_proj.register_forward_pre_hook(
            lambda mod, inp, e=e: seen.update({e: inp[0].shape[0]})) for e in range(E)]
        with torch.no_grad():
            d_all = float((m(x).logits - ref).abs().max())
        tokens = x.numel()
        check("all-expert calibration: every expert sees every token",
              all(seen[e] == tokens for e in range(E)), str(dict(seen)))
        check("all-expert calibration: forward unchanged", d_all < 1e-5, f"max abs diff {d_all}")
        seen.clear()
        for ex in experts:
            ex.calibrate_all_experts = False
        with torch.no_grad():
            d_routed = float((m(x).logits - ref).abs().max())
        check("routed mode: each expert sees only its own tokens",
              sum(seen.values()) == tokens * TOPK and max(seen.values()) < tokens, str(dict(seen)))
        check("routed mode: forward unchanged", d_routed < 1e-5, f"max abs diff {d_routed}")
        for h in hooks:
            h.remove()
    check("the replacement is permanent",
          all(isinstance(m.model.layers[i].mlp.experts, SequentialCohere2MoeExperts) for i in range(1, L)))
    sd = m.state_dict()
    sd.pop("lm_head.weight", None)   # tied to the embedding: in the state dict, never on disk
    check("state dict is the checkpoint's key set", set(sd) == set(ta),
          f"only in model: {sorted(set(sd) - set(ta))[:3]} only on disk: {sorted(set(ta) - set(sd))[:3]}")
    check("every tensor equals the checkpoint's", all(torch.equal(sd[k], ta[k]) for k in ta if k in sd))
    check("gate rows are the first half of the fused tensor, up rows the second",
          torch.equal(sd["model.layers.1.mlp.experts.3.gate_proj.weight"], fused_gate_up[3, :I])
          and torch.equal(sd["model.layers.1.mlp.experts.3.up_proj.weight"], fused_gate_up[3, I:]))

    print("3. plain save of the replaced model")
    b = os.path.join(out, "B-unfused-fp")
    m.save_pretrained(b)
    tb = tensors(b)
    check("same keys and values as the original checkpoint", set(tb) == set(ta) and all(torch.equal(tb[k], ta[k]) for k in ta),
          str(shape_of(set(tb) ^ set(ta))))
    back = AutoModelForCausalLM.from_pretrained(b, dtype=torch.float32).eval()
    with torch.no_grad():
        d = float((back(x).logits - ref).abs().max())
    check("reloads into the fused class with identical logits", d == 0.0, f"max abs diff {d}")
    del back, m

    print(f"4. GPTQ W4A16 through oneshot, fused model, layout {args.layout}")
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    dm = device_map_for(args.layout, fused)
    kw = {"device_map": dm, "offload_folder": os.path.join(out, "offload")} if dm else {}
    m = AutoModelForCausalLM.from_pretrained(a, dtype=torch.float32, **kw).eval()
    if dm:
        print(f"  device map: {dm}")
    check("the model handed to oneshot is fused (the recipe does no surgery)",
          not any(isinstance(mod, SequentialCohere2MoeExperts) for mod in m.modules()))
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({f"t{i}": i for i in range(V)}, unk_token="t1")),
                                  pad_token="t0", unk_token="t1", bos_token="t2", eos_token="t3")
    torch.manual_seed(1)
    ds = Dataset.from_dict({"input_ids": [torch.randint(4, V, (96,)).tolist() for _ in range(32)],
                            "attention_mask": [[1] * 96 for _ in range(32)]})
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head", r"re:.*mlp\.gate$"])
    oneshot(model=m, dataset=ds, recipe=recipe, max_seq_length=96, num_calibration_samples=32,
            processor=tok, moe_calibrate_all_experts=True)
    check("oneshot left every MoE layer's experts in per-expert form",
          all(isinstance(m.model.layers[i].mlp.experts, SequentialCohere2MoeExperts) for i in range(1, L)))
    quantized = {k for k, mod in m.named_modules() if getattr(mod, "quantization_scheme", None) is not None}
    want = ({f"model.layers.{i}.self_attn.{p}_proj" for i in range(L) for p in "qkvo"}
            | {f"model.layers.0.mlp.{p}_proj" for p in PROJ} | expert_names)
    check(f"exactly the {len(want)} intended Linears are quantized (all {len(expert_names)} expert Linears among them)",
          quantized == want, f"missing {sorted(want - quantized)[:3]} extra {sorted(quantized - want)[:3]}")
    check("routers and lm_head are left alone", not any(k.endswith("mlp.gate") or k == "lm_head" for k in quantized))
    qw = {k: mod.weight.detach().clone().cpu() for k, mod in m.named_modules() if k in quantized}
    levels = max(int(torch.unique(w[0, :128]).numel()) for w in qw.values())
    check("weights are on a 4-bit grid per group (at most 16 values in a 128-column group of one row)", levels <= 16, str(levels))
    changed = sum(not torch.equal(qw[k].float(), ta[k + ".weight"].float()) for k in expert_names)
    check("every expert Linear was actually rewritten by GPTQ", changed == len(expert_names), f"{changed} of {len(expert_names)}")
    with torch.no_grad():
        qlog = m(x.to(m.device)).logits
    check("the quantized model still runs and is finite", bool(torch.isfinite(qlog).all()))

    print("5. compressed save")
    c = os.path.join(out, "C-ct")
    m.save_pretrained(c, save_compressed=True)
    tc = tensors(c)
    exp = [k for k in tc if ".mlp.experts." in k]
    # symmetric W4: compressed-tensors writes no zero point
    check("per-expert packed weights, scales and shapes",
          all(f"{n}.{s}" in tc for n in expert_names for s in ("weight_packed", "weight_scale", "weight_shape")),
          str(shape_of(exp)))
    check("no dense expert weight and no fused tensor in the compressed checkpoint",
          not any(k.endswith(("_proj.weight", "experts.gate_up_proj", "experts.down_proj")) for k in exp), str(shape_of(exp)))
    qc = json.load(open(os.path.join(c, "config.json"))).get("quantization_config") or {}
    check("config carries a pack-quantized W4 scheme", qc.get("format") == "pack-quantized"
          and any(g.get("weights", {}).get("num_bits") == 4 for g in (qc.get("config_groups") or {}).values()), str(qc)[:200])
    check("routers stay dense", all(f"model.layers.{i}.mlp.gate.weight" in tc for i in range(1, L)))
    check("nothing but the quantized Linears is packed",
          {k[:-len(".weight_packed")] for k in tc if k.endswith(".weight_packed")} == want)

    print("6. compressed-tensors -> AWQ")
    dq = os.path.join(out, "D-awq")
    r = subprocess.run([sys.executable, os.path.join(HERE, "convert_moe_ct_to_awq.py"), c, dq, "--group-size", "128"],
                       capture_output=True, text=True)
    check("convert_moe_ct_to_awq.py exits 0", r.returncode == 0, (r.stderr or r.stdout)[-400:])
    if r.returncode == 0:
        td = tensors(dq)
        check("per-expert qweight / qzeros / scales under the names the serving loader maps",
              all(f"{n}.{s}" in td for n in expert_names for s in ("qweight", "qzeros", "scales")),
              str(shape_of(k for k in td if ".experts." in k)))
        check("nothing compressed-tensors-shaped is left", not any("weight_packed" in k or "weight_scale" in k for k in td))

        def dequant(prefix: str) -> torch.Tensor:
            """AWQ layout -> dense [out, in]: qweight is [in, out/8] int32 with 4-bit values in AWQ order."""
            order = [0, 4, 1, 5, 2, 6, 3, 7]
            qwt, qz, sc = td[prefix + ".qweight"], td[prefix + ".qzeros"], td[prefix + ".scales"]

            def unpack(p):
                return torch.stack([(p >> (order[i] * 4)) & 0xF for i in range(8)], dim=-1).reshape(p.shape[0], -1)
            w, z = unpack(qwt).float(), unpack(qz).float()      # [in, out], [groups, out]
            g = w.shape[0] // z.shape[0]
            return ((w - z.repeat_interleave(g, dim=0)) * sc.float().repeat_interleave(g, dim=0)).T
        worst = 0.0
        for name in (f"model.layers.1.mlp.experts.{E - 1}.gate_proj", "model.layers.2.mlp.experts.0.up_proj",
                     "model.layers.3.mlp.experts.2.down_proj", "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"):
            worst = max(worst, float((dequant(name) - qw[name].float()).abs().max()))
        check("AWQ tensors dequantize to the weights GPTQ left in the model", worst < 2e-3, f"max abs diff {worst}")
        qd = json.load(open(os.path.join(dq, "config.json"))).get("quantization_config") or {}
        check("config says awq, 4 bits, group 128", qd.get("quant_method") == "awq" and qd.get("bits") == 4
              and qd.get("group_size") == 128, str(qd))

        print("7. check_awq_scales.py")
        r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "eval", "check_awq_scales.py"), dq, "--base", a],
                           capture_output=True, text=True)
        check("check_awq_scales.py --base accepts the converted checkpoint", r.returncode == 0,
              (r.stdout + r.stderr)[-500:])

    print(f"\n{N - len(FAILS)}/{N} passed (layout {args.layout})")
    for f in FAILS:
        print(f"FAIL {f}")
    if tmp_ctx:
        tmp_ctx.cleanup()
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
