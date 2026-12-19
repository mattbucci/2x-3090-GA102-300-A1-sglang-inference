"""Base vs compressed (REAP / REAM) BF16 checkpoint, language model only, teacher forced, in transformers.
Written for the Nemotron-3-Nano-Omni REAP-96 check (issue #19, benchmarks/quality/nemotron-reap96-2026-12-18.json).

Same instrument for both checkpoints (run once per checkpoint, compare the JSONs):
  * NLL per token on held-out text, three domains, packed into 512-token forwards (48 per domain):
      code  = evol-codealpaca rows 4096.. (the REAP pass saw rows 0..1023: same domain, unseen rows)
      math  = NuminaMath-CoT solutions (worked reasoning, a domain the REAP pass never saw)
      chat  = ShareGPT conversations (general assistant text, also unseen)
  * MMLU letter accuracy from the answer-letter logits after "Answer:" (4 questions per subject, 228 total),
    right-padded batches so every question's last real position is exact under causal attention + the SSM.
Usage: python lm_teacher_forced_compare.py <checkpoint> <out.json> [tokenizer dir, default the checkpoint]
       MMLU_ONLY=1 skips the NLL domains. Run in the quant env with HF_HUB_OFFLINE=1 once the datasets are cached.
"""
import json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quantize"))
import run_reap as R  # noqa: E402
from transformers import AutoConfig, AutoTokenizer  # noqa: E402
from datasets import load_dataset  # noqa: E402

path, outp = sys.argv[1], sys.argv[2]
TOKENIZER = sys.argv[3] if len(sys.argv) > 3 else path
SEQ, PER_DOMAIN = 512, 48  # the torch Mamba2 fallback needs scratch that grows with tokens per forward

tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
lm_only = R.language_model_loader(cfg, path)  # a wrapper checkpoint (Nemotron Omni): its language model alone
if lm_only:
    cls, lm_cfg, key_mapping = lm_only
    kw = {"config": lm_cfg, "key_mapping": key_mapping}
else:  # a plain checkpoint (Qwen3.5 / 3.6, Gemma 4): the whole model; run with REAP_NO_UNFUSE=1 for GPU placement
    cls, kw = R.pick_model_class(cfg), {"trust_remote_code": True}
t0 = time.time()
model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="auto",
                            max_memory={0: "14GiB", 1: "14GiB", "cpu": "48GiB"}, **kw)
model.eval()
dev = R._input_device(model)
print(f"loaded {path} in {time.time()-t0:.0f}s; experts={R.read_expert_counts(cfg)}", flush=True)


def packed(texts):
    eos, stream = tok.eos_token_id, []
    for t in texts:
        stream.extend(tok(t).input_ids + [eos])
        if len(stream) >= SEQ * PER_DOMAIN:
            break
    return [stream[i:i + SEQ] for i in range(0, SEQ * PER_DOMAIN, SEQ)]


def nll(seqs):
    tot, n = 0.0, 0
    for s in seqs:
        ids = torch.tensor([s], device=dev)
        with torch.no_grad():
            h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1]
            tgt = ids[0, 1:]
            for c in range(0, h.shape[0], 256):  # lm_head in chunks: full-vocab fp32 logits for 1024 rows is 0.5 GB
                lg = model.lm_head(h[c:c + 256]).float()
                tot += torch.nn.functional.cross_entropy(lg, tgt[c:c + 256].to(lg.device), reduction="sum").item()
        n += tgt.numel()
    return tot / n, n


res = {"checkpoint": path, "nll": {}}
code = load_dataset("theblackcat102/evol-codealpaca-v1", split="train[4096:6000]")
math = load_dataset("AI-MO/NuminaMath-CoT", split="train[:3000]")
chat = load_dataset("Aeala/ShareGPT_Vicuna_unfiltered", split="train[:2000]")
domains = {
    "code": [f"{r['instruction']}\n{r['output']}" for r in code],
    "math": [f"{r['problem']}\n{r['solution']}" for r in math],
    "chat": ["\n".join(m.get("value", "") for m in r["conversations"]) for r in chat if r.get("conversations")],
}
for name, texts in (domains.items() if not os.environ.get("MMLU_ONLY") else []):
    t = time.time()
    v, n = nll(packed(texts))
    res["nll"][name] = {"nll_per_token": round(v, 5), "tokens": n}
    print(f"nll {name}: {v:.4f} over {n} tokens ({time.time()-t:.0f}s)", flush=True)

mmlu = load_dataset("cais/mmlu", "all", split="test")
by_subj, qs = {}, []
for r in mmlu:
    if len(by_subj.setdefault(r["subject"], [])) < 4:
        by_subj[r["subject"]].append(r)
        qs.append(r)
letters = [tok(f" {c}", add_special_tokens=False).input_ids[-1] for c in "ABCD"]
correct, t, preds = 0, time.time(), {}
items = []
for k, r in enumerate(qs):
    p = f"{r['question']}\n" + "".join(f"{c}. {o}\n" for c, o in zip("ABCD", r["choices"])) + "Answer:"
    items.append((len(tok(p).input_ids), k, r, p))
items.sort()
groups, cur = [], []
for it in items:  # padded tokens per forward <= 512 (a longer question goes alone)
    # the torch Mamba2 path pads every row to a multiple of its 128-token chunk: budget the padded size
    if cur and (len(cur) + 1) * (-(-it[0] // 128) * 128) > 512:
        groups.append(cur); cur = []
    cur.append(it)
groups.append(cur)
for group in groups:
    batch = [it[2] for it in group]
    enc = [tok(it[3]).input_ids for it in group]
    L = max(map(len, enc))
    ids = torch.tensor([e + [tok.eos_token_id] * (L - len(e)) for e in enc], device=dev)
    with torch.no_grad():
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        last = h[torch.arange(len(enc)), torch.tensor([len(e) - 1 for e in enc])]
        logits = model.lm_head(last).float()
    for j, (e, r) in enumerate(zip(enc, batch)):
        pred = int(logits[j, letters].argmax())
        correct += int(pred == r["answer"])
        preds[group[j][1]] = pred
res["mmlu_letter"] = {"correct": correct, "total": len(qs), "forwards": len(groups), "preds": [preds[k] for k in range(len(qs))]}
print(f"mmlu letter: {correct}/{len(qs)} ({time.time()-t:.0f}s)", flush=True)
json.dump(res, open(outp, "w"), indent=2)
print("DONE-compare", flush=True)
