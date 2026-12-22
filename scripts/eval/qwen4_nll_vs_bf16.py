#!/usr/bin/env python3
"""Teacher-forced distance of a served Qwen4 checkpoint from its BF16 base (issue #60).

`build_qwen4_calibrated.py` leaves `heldout_bf16.json`: held-out token ids with the BF16 model's log-prob of each next
token and its top-1. This scores the same ids on a running server and reports, over all tokens, the NLL, the mean
absolute and RMS log-prob difference from BF16, and top-1 agreement. Paired per token, so it resolves checkpoint
differences that MMLU / HumanEval sample noise hides.

    python scripts/eval/qwen4_nll_vs_bf16.py --port 23334 --ref <ckpt>/heldout_bf16.json --out nll.json
"""
import argparse
import json
import os
import urllib.request

AUTH = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"} if os.environ.get("OPENAI_API_KEY") else {}


def score(port, ids):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0}, "return_logprob": True,
            "logprob_start_len": 0, "top_logprobs_num": 1}
    r = urllib.request.Request(f"http://localhost:{port}/generate", json.dumps(body).encode(),
                               {"Content-Type": "application/json", **AUTH})
    m = json.load(urllib.request.urlopen(r, timeout=600))["meta_info"]
    lp, top = m["input_token_logprobs"], m["input_top_logprobs"]
    # entry i scores ids[i]; entry 0 has no context
    if [t[1] for t in lp] != ids:
        raise SystemExit(f"server returned {len(lp)} logprobs that do not line up with {len(ids)} input ids")
    return [t[0] for t in lp[1:]], [t[0][1] for t in top[1:]]


IM_START, IM_END, NEWLINE, ASSISTANT = 248045, 248046, 198, 74455


def generated(ids):
    """Per scored token (ids[1:]): does the model itself write it? Chat samples: the assistant turns, their
    <|im_end|> included. The rest of a chat (system, user, tool text) is never a training target and reads
    4-12 nats a token in BF16 too, so its noise swamps a comparison. Raw text (no chat markup): every token."""
    if IM_START not in ids:
        return [True] * (len(ids) - 1)
    out, state, head = [], "out", []
    for t in ids:
        out.append(state == "assistant")
        if t == IM_START:
            state, head = "head", []
        elif state == "head":
            if t == NEWLINE:
                state = "assistant" if head == [ASSISTANT] else "other"
            head.append(t)
        elif t == IM_END:
            state = "out"
    return out[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for s in json.load(open(a.ref))["samples"]:
        lp, top = score(a.port, s["ids"])
        d = [x - y for x, y in zip(lp, s["logprob"], strict=True)]
        g = generated(s["ids"])
        rows.append({"g_tokens": sum(g), "g_nll": -sum(x for x, k in zip(lp, g) if k),
                     "g_nll_bf16": -sum(x for x, k in zip(s["logprob"], g) if k),
                     "g_abs": sum(abs(x) for x, k in zip(d, g) if k),
                     "g_top1": sum(x == y for x, y, k in zip(top, s["top1"], g) if k),
                     "logprob": [round(x, 5) for x in lp], "top1_ids": top, "source": s["source"], "tokens": len(d), "nll": -sum(lp), "nll_bf16": -sum(s["logprob"]),
                     "abs": sum(map(abs, d)), "sq": sum(x * x for x in d),
                     "top1": sum(x == y for x, y in zip(top, s["top1"], strict=True))})
    n = sum(r["tokens"] for r in rows)
    t = {k: sum(r[k] for r in rows) / n for k in ("nll", "nll_bf16", "abs", "sq", "top1")}
    out = {"tokens": n, "nll": t["nll"], "nll_bf16": t["nll_bf16"], "mean_abs_dlogprob": t["abs"],
           "rms_dlogprob": t["sq"] ** 0.5, "top1_agreement": t["top1"]}
    ng = sum(r["g_tokens"] for r in rows)
    out["generated_tokens"] = ng  # the numbers to compare checkpoints on
    out.update({f"generated_{k}": sum(r[f"g_{k}"] for r in rows) / ng for k in ("nll", "nll_bf16", "abs", "top1")})
    out["samples"] = rows
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in out.items() if k != "samples"))


if __name__ == "__main__":
    main()
