#!/usr/bin/env python3
"""Build a calibrated INT4 Qwen4-35B-A3B (issue #60): the community checkpoint's layout with its 40 x 256 routed
experts re-rounded against real activations. Everything else (BF16 dense parts, FP8 n-gram table, the MTP draft's
RTN experts, vision, tokenizer, config) is hard-linked from the served checkpoint, so serving and patches do not
change and an A/B is one directory swap.

Layer-sequential, BF16 activations propagated (the Flint calibrator's scheme):
  1. render the calibration samples (reference chat encoder; reasoning + code, raw code, tool-call conversations,
     instruction pairs, image descriptions — never SWE-bench text) and catch every sample's input to layer 0;
  2. for each decoder layer: materialize its BF16 experts on the device, run all samples through the layer while
     accumulating per-expert Grams of the gate/up input and of the routing-weighted gate*up product, write the
     layer's outputs back as the next layer's inputs;
  3. GPTQ each expert onto the served grid (`quantize_qwen4_expert_gptq.gptq`: expert Gram shrunk toward the
     layer Gram, 10 % damping on gate/up, 100 % on down; experts below --min-tokens keep the served RTN rounding),
     record the layer's held-out output error RTN vs calibrated, pack (`qwen4_ct_pack`) and write the two
     safetensors files the served checkpoint has for that layer.

    python scripts/quantize/build_qwen4_calibrated.py --out ~/models-ext/Qwen4-35B-A3B-W4A16-calib \
        --samples 256 --seq-len 1024 --device cuda:0
    # CPU smoke: --device cpu --samples 8 --seq-len 512 --layers 3 --out /data/tmp/qwen4-calib/build-smoke

Env: quant-qwen4. A GPU build is a calibration under Rule 1 (no serving or eval on the cards meanwhile).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_reference import bf16, load_reference  # noqa: E402
from qwen4_collect_moe_inputs import _ids, build_samples  # noqa: E402
from quantize_qwen4_expert_gptq import batched, gptq, group_scales, rtn  # noqa: E402
from qwen4_ct_pack import quantize_to_tensors  # noqa: E402


class _Stop(Exception):
    pass


# ----------------------------------------------------------------------------------------------- calibration data
def tool_samples(tok, n: int, seq_len: int, seed: int):
    """Tool-call conversations (Hermes function-calling v1): tools passed to the encoder, calls as tool_calls,
    results as tool turns — the shape an agent scaffold sends."""
    from datasets import load_dataset

    rng = random.Random(seed)
    rows = []
    for cfg in ("func_calling", "func_calling_singleturn", "glaive_func_calling"):
        try:
            rows += list(load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train"))
        except Exception as e:  # noqa: BLE001
            print(f"  hermes {cfg}: {type(e).__name__}", flush=True)
    rng.shuffle(rows)
    out = []
    call_re = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
    for ex in rows:
        try:
            tools = json.loads(ex["tools"]) if isinstance(ex["tools"], str) else ex["tools"]
            msgs = []
            for t in ex["conversations"]:
                who, val = t["from"], t["value"]
                if who == "system":
                    continue
                if who == "human":
                    msgs.append({"role": "user", "content": val})
                elif who == "gpt":
                    calls = [json.loads(c) for c in call_re.findall(val)]
                    text = call_re.sub("", val).strip()
                    m = {"role": "assistant", "content": text}
                    if calls:
                        m["tool_calls"] = [{"type": "function", "function": {
                            "name": c["name"], "arguments": c.get("arguments", {})}} for c in calls]
                    msgs.append(m)
                elif who == "tool":
                    msgs.append({"role": "tool", "content": re.sub(r"</?tool_response>", "", val).strip()})
            if not any(m.get("tool_calls") for m in msgs):
                continue
            ids = _ids(tok, msgs, tools=tools)
        except Exception:  # noqa: BLE001 — malformed rows are skipped, not fatal
            continue
        if len(ids) < 128:
            continue
        out.append({"source": "tools", "ids": ids[:seq_len]})
        if len(out) >= n:
            break
    print(f"  tools: {len(out)} samples", flush=True)
    return out


def image_samples(base: str, n: int, seed: int):
    """Image + description turns (Flickr30k images, the five reference captions as the answer) rendered with the
    reference processor, so the experts see vision-token hidden states (the served model is multimodal)."""
    import glob
    import io

    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import AutoProcessor

    if n <= 0:
        return []
    proc = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    files = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--lmms-lab--flickr30k/snapshots/*/data/*.parquet")))
    if not files:
        print("  images: flickr30k not cached, none", flush=True)
        return []
    rows = pq.read_table(files[seed % len(files)]).slice(0, 4 * n).to_pylist()
    random.Random(seed).shuffle(rows)
    prompts = ("Describe this image.", "What is happening in this picture?", "Give a detailed caption for this photo.")
    out = []
    for i, r in enumerate(rows[:n]):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        caps = r["caption"] if isinstance(r["caption"], list) else [r["caption"]]
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompts[i % 3]}]},
                {"role": "assistant", "content": " ".join(caps)}]
        enc = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", preserve_thinking=True)
        mm = {k: v for k, v in enc.items() if k in ("pixel_values", "image_grid_thw", "mm_token_type_ids")}
        out.append({"source": "image", "ids": enc["input_ids"][0].tolist(), "mm": mm})
    print(f"  images: {len(out)} samples", flush=True)
    return out


# ----------------------------------------------------------------------------------------------- build
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B"))
    ap.add_argument("--served", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B-W4A16"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--tool-frac", type=float, default=0.2)
    ap.add_argument("--image-frac", type=float, default=0.1)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--heldout", type=int, default=8, help="samples kept out of the Grams, for the per-layer report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0", help="reference model + layer forwards")
    ap.add_argument("--qdevice", default=None, help="Grams + GPTQ (default: --device); cuda:1 splits the ~16 GB of "
                    "per-layer quantizer state from the model")
    ap.add_argument("--layers", type=int, default=0, help="stop after N layers (smoke); 0 = all")
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--shrink", type=float, default=1.0)
    ap.add_argument("--percdamp", type=float, default=0.1)
    ap.add_argument("--down-percdamp", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=32)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    qdev = torch.device(a.qdevice or a.device)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    model, tok, ckpt = load_reference(a.base, a.device, vision=a.image_frac > 0)
    n_tool, n_img = int(a.samples * a.tool_frac), int(a.samples * a.image_frac)
    samples = (tool_samples(tok, n_tool, a.seq_len, a.seed) + image_samples(a.base, n_img, a.seed)
               + build_samples(tok, a.samples - n_tool - n_img, a.seq_len, a.seed))
    random.Random(a.seed).shuffle(samples)
    n_cal = len(samples) - a.heldout
    text = model.model.language_model
    layers = text.layers
    n_layers = a.layers or len(layers)

    # 1. inputs to layer 0
    caught = []

    def catch(mod, args, kwargs):
        caught.append((args[0] if args else kwargs.pop("hidden_states"), kwargs))
        raise _Stop

    h = layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    for smp in samples:
        try:
            mm = {k: (v.to(dev, model.dtype) if k == "pixel_values" else v.to(dev)) for k, v in smp.get("mm", {}).items()}
            model(input_ids=torch.tensor([smp["ids"]], device=dev), use_cache=False, **mm)
        except _Stop:
            pass
    h.remove()
    hs = [c[0].cpu() for c in caught]  # 256 x 1024 x (4 x 2048) bf16 = 4.3 GB: host side between layers
    kws = [c[1] for c in caught]
    if any(k.get(n) is not None for k in kws for n in ("cache", "past_key_values")):  # every layer would leave its state on the GPU
        raise RuntimeError("the captured layer arguments hold a cache")
    print(f"caught {len(hs)} samples ({sum(x.shape[1] for x in hs)} tokens, {n_cal} for the Grams) "
          f"in {time.time() - t_start:.0f} s", flush=True)

    report = []
    for li in range(n_layers):
        t0 = time.time()
        layer = layers[li]
        ex = layer.mlp.experts
        E = ex.num_experts
        Wgu_cpu = torch.stack([bf16(ex.gate_up[e]) for e in range(E)])        # [E, 2I, H] bf16
        Wd_cpu = torch.stack([bf16(ex.down[e]) for e in range(E)])            # [E, H, I]
        Wgu, Wd = Wgu_cpu.to(dev), Wd_cpu.to(dev)
        H, I = Wd.shape[1], Wd.shape[2]
        Ge = torch.zeros(E, H, H, device=qdev)
        Gd = torch.zeros(E, I, I, device=qdev)
        cnt = torch.zeros(E, device=qdev)
        Gs = torch.zeros(H, H, device=qdev)
        ns = [0]
        held = []
        state = {"cal": True}

        def fwd(hidden_states, top_k_index, top_k_weights, _ex=ex):
            x = hidden_states
            out = torch.zeros_like(x)
            xf = x.to(qdev, torch.float32)
            if state["cal"]:
                Gs.addmm_(xf.T, xf)
                ns[0] += x.shape[0]
            else:
                held.append((x.to(qdev, torch.bfloat16), top_k_index.to(qdev, torch.int16), top_k_weights.to(qdev, torch.float32)))
            for e in torch.unique(top_k_index).tolist():
                rows, pos = torch.where(top_k_index == e)
                xe = x[rows]
                g, u = torch.nn.functional.linear(xe.to(Wgu.dtype), Wgu[e]).chunk(2, dim=-1)
                mid = _ex.act_fn(g) * u
                y = torch.nn.functional.linear(mid, Wd[e])
                w = top_k_weights[rows, pos]
                if state["cal"]:
                    xef = xe.to(qdev, torch.float32)
                    Ge[e].addmm_(xef.T, xef)
                    mw = (mid.float() * w[:, None].float()).to(qdev)
                    Gd[e].addmm_(mw.T, mw)
                    cnt[e] += rows.numel()
                out.index_add_(0, rows, (y * w[:, None].to(y.dtype)).to(out.dtype))
            return out

        ex.forward = fwd
        for n in range(len(hs)):
            state["cal"] = n < n_cal
            hs[n] = layer(hs[n].to(dev), **kws[n]).cpu()
        del ex.forward, Wgu, Wd
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 3. quantize
        Gs /= max(ns[0], 1)
        has = cnt >= a.min_tokens
        tr = Ge.diagonal(dim1=1, dim2=2).sum(1) / cnt.clamp_min(1) / Gs.diagonal().sum()
        Ge /= cnt.clamp_min(1)[:, None, None]
        for e in range(E):  # in place: Ge is 4.3 GB, the broadcast form peaks at four copies of it
            Ge[e].add_(Gs * (a.shrink * tr[e]))
        Ge[~has] = Gs
        Gd /= cnt.clamp_min(1)[:, None, None]
        Wguf, Wdf = Wgu_cpu.to(qdev, torch.float32), Wd_cpu.to(qdev, torch.float32)
        s_gu_rtn, s_d = group_scales(Wguf), group_scales(Wdf)
        r_gu, r_d = rtn(Wguf, s_gu_rtn), rtn(Wdf, s_d)
        q_gu, s_gu = batched(gptq, Wguf, Ge, a.chunk, percdamp=a.percdamp)
        del Ge
        q_d, s_dq = r_d.clone(), s_d.clone()
        hi = has.nonzero().flatten()
        if hi.numel():
            q_d[hi], s_dq[hi] = batched(gptq, Wdf[hi], Gd[hi], a.chunk, percdamp=a.down_percdamp)

        # held-out report: routed-experts output error, RTN (as served) vs calibrated
        def routed(xh, ih, wh, A, B):
            out = torch.zeros(xh.shape[0], H, device=qdev)
            ih = ih.long()
            for e in torch.unique(ih).tolist():
                rows, pos = torch.where(ih == e)
                g, u = (xh[rows] @ A[e].T).chunk(2, dim=-1)
                out.index_add_(0, rows, ((torch.nn.functional.silu(g) * u) @ B[e].T) * wh[rows, pos][:, None])
            return out
        num_r = num_q = den = 0.0
        for xh, ih, wh in held:
            xh = xh.float()
            ref = routed(xh, ih, wh, Wguf, Wdf)
            den += float((ref ** 2).sum())
            num_r += float(((routed(xh, ih, wh, r_gu, r_d) - ref) ** 2).sum())
            num_q += float(((routed(xh, ih, wh, q_gu, q_d) - ref) ** 2).sum())
        rec = {"layer": li, "experts_calibrated": int(has.sum()), "rows_median": float(cnt.median()),
               "heldout_err_rtn": (num_r / den) ** 0.5 if den else None,
               "heldout_err_calib": (num_q / den) ** 0.5 if den else None, "seconds": round(time.time() - t0, 1)}
        report.append(rec)

        # 4. pack + write this layer's two files, names as served
        from safetensors.torch import save_file
        from qwen4_ct_pack import dequant
        p = f"model.language_model.layers.{li}.mlp.experts."
        gate_up, down = {}, {}
        for e in range(E):
            gq, uq = q_gu[e, :I].cpu(), q_gu[e, I:].cpu()
            gs, us = s_gu[e, :I].cpu(), s_gu[e, I:].cpu()
            for fam, Wq, sc, dst in (("gate_proj", gq, gs, gate_up), ("up_proj", uq, us, gate_up),
                                     ("down_proj", q_d[e].cpu(), s_dq[e].cpu(), down)):
                t = quantize_to_tensors(Wq, sc)
                if e % 64 == 0:  # the stored tensors must decode to exactly what GPTQ produced
                    bad = (dequant(t) - Wq.float()).abs().max().item()
                    if bad > 0:
                        raise RuntimeError(f"layer {li} expert {e} {fam}: packed weights off the grid by {bad:g}")
                for k, v in t.items():
                    dst[f"{p}{e}.{fam}.{k}"] = v
        save_file(gate_up, os.path.join(a.out, f"model-experts-l{li:02d}-gate_up.safetensors"), metadata={"format": "pt"})
        save_file(down, os.path.join(a.out, f"model-experts-l{li:02d}-down.safetensors"), metadata={"format": "pt"})
        del Gd, Wguf, Wdf, q_gu, q_d, r_gu, r_d, held
        if qdev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"layer {li:2d}: calibrated {rec['experts_calibrated']}/{E} experts (median {rec['rows_median']:.0f} rows), "
              f"held-out err RTN {rec['heldout_err_rtn'] or 0:.4f} -> calib {rec['heldout_err_calib'] or 0:.4f}, "
              f"{rec['seconds']:.0f} s" + (f", GPU {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB held" if dev.type == "cuda" else ""),
              flush=True)
        json.dump({"args": vars(a), "samples": [{"source": s["source"], "tokens": len(s["ids"])} for s in samples],
                   "layers": report}, open(os.path.join(a.out, "calib.json"), "w"), indent=1)

    # BF16 next-token log-probs on the held-out text samples: the reference for scripts/eval/qwen4_nll_vs_bf16.py
    ref = []
    for n in range(n_cal, len(hs)):
        if samples[n]["source"] == "image":
            continue
        lp = torch.log_softmax(model.lm_head(text.hyper_connection_mixer(hs[n].to(dev))).float()[0], -1)
        ids = samples[n]["ids"]
        nxt = torch.tensor(ids[1:], device=dev)
        ref.append({"source": samples[n]["source"], "ids": ids, "top1": lp[:-1].argmax(-1).tolist(),
                    "logprob": [round(v, 5) for v in lp[:-1].gather(1, nxt[:, None])[:, 0].tolist()]})
    json.dump({"layers": n_layers, "samples": ref}, open(os.path.join(a.out, "heldout_bf16.json"), "w"))
    tot = sum(len(r["logprob"]) for r in ref)
    print(f"BF16 held-out NLL {-sum(sum(r['logprob']) for r in ref) / max(tot, 1):.4f} over {tot} tokens", flush=True)

    # 5. everything else from the served checkpoint (hard links where possible)
    if n_layers == len(layers):
        for name in os.listdir(a.served):
            src, dst = os.path.join(a.served, name), os.path.join(a.out, name)
            if os.path.exists(dst) or name.startswith("model-experts-l"):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        missing = [f"model-experts-l{li:02d}-{p}.safetensors" for li in range(n_layers) for p in ("gate_up", "down")
                   if not os.path.exists(os.path.join(a.out, f"model-experts-l{li:02d}-{p}.safetensors"))]
        print("complete" if not missing else f"MISSING {missing}", flush=True)
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
