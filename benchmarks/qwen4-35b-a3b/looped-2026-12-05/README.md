# Looped Qwen4-35B-A3B on 2x RTX 3090 (issue #45)

Adapter `sliderforthewin/Looped-Qwen4-35B-A3B` `ckpt_best.safetensors` (`looped-qwen4-exp-v1`, MIT, trainer
`jasontitus/loopedqwen-next`): the core L12..27 runs T times, each extra pass from a workspace entry (anchor = the
state after L11, plus the previous pass's L27 output) with cross-pass mixers ahead of L15 / 19 / 23 / 27; every LoRA B
in the checkpoint is zero. Served through `patches/qwen4/003` (`QWEN4_LOOP=T`, no draft) on the community INT4-RTN
base (`Nicolassuez/Qwen4-35B-A3B-W4A16`); the adapter was trained on Qwen's FP8 base.

Port checks: entry and mixers match a reference re-implementation of the trainer's `loop_math.py` to 7.6e-6 absolute
for T = 2..4, every pass slot; extra passes are extra layer ids (own KV / QSA indexer / GDN state), core weights
shared after load (8.35 GiB per card released at T=3, 4.18 at T=2).

| | stock (T=1) | T=3, passes skipped (control) | **T=2** | **T=3** |
|---|---|---|---|---|
| text NLL, 28 chunks (platypus / scheduler.py / quality-evals.md) | 1.5899 | 1.5858 | 1.5889 | 1.5920 |
| GSM8K 40: correct, mean / median reasoning tokens | 39 · 94 / 64 | — | 38 · 86 / 62 | 37 · 90 / 70 |
| MMLU 30 / HumanEval 25 / needle to 250K | 28 / 25 / 15 of 15 | — | 28 / 24 / 9 of 9 | 27 / 25 / 9 of 9 |
| capabilities (basic, tool, thinking, image, video) | 5/5 | — | 5/5 | 5/5 |
| 256K reasoning probe | 100 % | — | — | 100 % |
| decode, natural text, 32K / 131K / 258K (tok/s) | 117 / 117 / 117 | — | 84 / 83 / 83 | 66 / 65 / 65 |
| cold TTFT at 258K | 26.0 s | — | 38.4 s | 50.5 s |
| KV pool (tokens) | 601K | 287K | 404K | 287K |

Reading: the port runs and keeps every capability, but on these instruments the loop shows no gain over the
same-plumbing control (NLL +0.003 / +0.006 nats against a 0.004-nat plumbing noise floor; GSM8K within noise;
thinking was already short, median 64 tokens) and costs 1.4x / 1.8x in decode and prefill. The card's gains are on
long-reasoning suites (LiveCodeBench v6 +18 pp, AIME, BFCL at 28K budgets on the FP8 base), which these probes do
not exercise; that replication is the open question. The skip-passes control is the right baseline for the NLL:
cutting the stack (completing the deferred all-reduce, recomputing the next layer's norm) moves bf16 rounding by
about as much as the adapter's own published gain (0.0076 nats).

Files: `nll-*.json` (`scripts/eval/served_text_nll.py`, 2000-char chunks: 8000-char prompts OOMed the full-vocab
logprob pass beside the pool), `think-*.json` (`scripts/eval/probe_thinking_length.py`), quality receipts
`benchmarks/quality/{qwen4-t2,qwen4-t3,cap-qwen4-loop2,cap-qwen4-loop3,quality256k-qwen4-loop3}.json`, decode
`benchmarks/qwen4-35b-a3b/results-natural-loop{2,3}.json`.
