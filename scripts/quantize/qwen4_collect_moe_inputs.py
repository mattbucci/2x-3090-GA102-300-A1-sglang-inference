#!/usr/bin/env python3
"""Capture what Qwen4's routed experts see on calibration text (issue #60, calibrated checkpoint, step 2).

Runs the BF16 reference forward (`qwen4_reference.py`) over rendered calibration samples and saves, per layer, the
MoE block's input rows, the router's top-k expert ids and their weights. Those three are everything a per-expert
calibrator needs (the expert Grams and the gate/up product are recomputed from them with the BF16 weights), and
keeping the rows instead of the Grams lets one capture serve several quantizer settings and a held-out split.

Text is rendered with the checkpoint's reference chat encoder (`tokenizer.apply_chat_template(..., tokenize=True)`
from encoding_qwen4.py), thinking kept in the history. Sources: AM-Thinking code (reasoning + code), the-stack-smol
(raw code), Open-Platypus (instruction pairs). No SWE-bench text: that is the eval.

    python scripts/quantize/qwen4_collect_moe_inputs.py --out /data/tmp/qwen4-calib/smoke --layers 0 1 2 \
        --samples 24 --seq-len 1024 --device cpu

Writes <out>/layer<NN>.pt = {"x": [N, H] fp16, "idx": [N, k] int16, "w": [N, k] fp16, "sample": [N] int16} and
<out>/meta.json. `--layers` stops the forward after the last requested layer.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_reference import load_reference  # noqa: E402


class _Stop(Exception):
    pass


def _ids(tok, msgs, **kw):
    enc = tok.apply_chat_template(msgs, tokenize=True, return_dict=True, preserve_thinking=True, **kw)
    ids = enc["input_ids"]
    return ids[0] if ids and isinstance(ids[0], list) else list(ids)


def build_samples(tok, n: int, seq_len: int, seed: int):
    from datasets import load_dataset

    rng = random.Random(seed)
    quota = {"am-code": n // 2, "stack": n // 4}
    quota["platypus"] = n - sum(quota.values())
    out = []

    def take(source, it):
        got = 0
        for ids in it:
            if len(ids) < 128:
                continue
            if len(ids) > seq_len:
                off = rng.randint(0, len(ids) - seq_len)
                ids = ids[off: off + seq_len]
            out.append({"source": source, "ids": ids})
            got += 1
            if got >= quota[source]:
                break
        print(f"  {source}: {got} samples", flush=True)

    def am():
        ds = load_dataset("a-m-team/AM-Thinking-v1-Distilled", split="train", streaming=True, data_files="code.jsonl")
        for ex in ds.shuffle(seed=seed, buffer_size=500):
            conv = ex["conversations"]
            info = (conv[1].get("info") or {}) if len(conv) > 1 else {}
            think, ans = info.get("think_content"), info.get("answer_content")
            if not think or not ans:
                continue
            yield _ids(tok, [{"role": "user", "content": conv[0]["value"]},
                             {"role": "assistant", "reasoning_content": think, "content": ans}])

    def stack():
        its = [iter(load_dataset("bigcode/the-stack-smol", data_dir=f"data/{lang}", split="train", streaming=True)
                    .shuffle(seed=seed, buffer_size=200)) for lang in ("python", "typescript", "go", "rust")]
        while True:
            for it in its:
                yield tok(next(it)["content"]).input_ids

    def platypus():
        ds = load_dataset("garage-bAInd/Open-Platypus", split="train")
        order = list(range(len(ds)))
        rng.shuffle(order)
        for i in order:
            ex = ds[i]
            yield _ids(tok, [{"role": "user", "content": ex["instruction"]}, {"role": "assistant", "content": ex["output"]}])

    take("am-code", am())
    take("stack", stack())
    take("platypus", platypus())
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.expanduser("~/models-ext/Qwen4-35B-A3B"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, tok, _ = load_reference(a.base, a.device)
    samples = build_samples(tok, a.samples, a.seq_len, a.seed)
    layers = model.model.language_model.layers
    want, last = set(a.layers), max(a.layers)
    store = {i: {"x": [], "idx": [], "w": [], "sample": []} for i in want}
    cur = {"sample": 0}

    def make_hook(i):
        def hook(mod, args, output):
            x = args[0].reshape(-1, args[0].shape[-1])
            _, w, idx = output
            s = store[i]
            s["x"].append(x.detach().to("cpu", torch.float16))
            s["idx"].append(idx.detach().to("cpu", torch.int16))
            s["w"].append(w.detach().to("cpu", torch.float16))
            s["sample"].append(torch.full((x.shape[0],), cur["sample"], dtype=torch.int16))
        return hook

    def stop_hook(mod, args, output):
        raise _Stop

    handles = [layers[i].mlp.gate.register_forward_hook(make_hook(i)) for i in want]
    if last < len(layers) - 1:
        handles.append(layers[last].register_forward_hook(stop_hook))
    t0 = time.time()
    with torch.no_grad():
        for n, smp in enumerate(samples):
            cur["sample"] = n
            try:
                model(input_ids=torch.tensor([smp["ids"]], device=a.device))
            except _Stop:
                pass
            print(f"  sample {n + 1}/{len(samples)} ({smp['source']}, {len(smp['ids'])} tokens) {time.time() - t0:.0f} s", flush=True)
    for h in handles:
        h.remove()
    for i in sorted(want):
        s = store[i]
        torch.save({k: torch.cat(v) for k, v in s.items()}, os.path.join(a.out, f"layer{i:02d}.pt"))
    json.dump({"base": a.base, "layers": sorted(want), "seq_len": a.seq_len, "seed": a.seed,
               "samples": [{"source": s["source"], "tokens": len(s["ids"])} for s in samples]},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {len(want)} layers, {sum(len(s['ids']) for s in samples)} tokens -> {a.out}")


if __name__ == "__main__":
    main()
