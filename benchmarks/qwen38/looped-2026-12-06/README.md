# Looped Qwen3.8-27B on the AWQ INT4 `qwen38` (patch 105, opt-in `QWEN38_LOOP=T`)

Port of R9700 patch 154 (the jasontitus/loopedqwen v3.1 adapter, MIT; `sliderforthewin/Looped-Qwen3.8-27B`
`v3.1/ckpt_200.safetensors`, sha256 `f2f8e31f…1ec1f6`) to this rig's v1.0.0 tree. Layers 24..39 run T times; the
extra passes are layer ids 64+ with their own KV and DeltaNet state, their weights shared with the stock core
after quantization; the rank-16 LoRA is an additive side path beside the Marlin INT4 linears. Issue #43.

One port difference that matters on CUDA: R9700's `qkv_proj` delta sits on the HIP prepare path. This tree
takes `forward_prepare_cuda_fused`, so every attention prepare path now projects through one helper that adds
the delta. CPU unit test against the reference repo's own code: `patches/tests/test_qwen38_loop.py` (10/10).

## Boot (TP=2, 262K window, no draft)

| arm | layers | KV pool (tokens) | notes |
|---|---|---|---|
| stock | 64 | 548,987 | |
| T=2 | 80 | 396,816 | 168 LoRA pairs on 28 layers a rank; 284 core tensors shared, 1.54 GiB released a rank |
| T=3 | 96 | 296,308 | |

Shard check at boot: 42 unquantized weights and 168 INT4 scale tables equal the checkpoint's rows for this
rank, 0 differ.

## Is the delta applied on every path?

Greedy fingerprints (reasoning + answer sha) on a short prompt, a code prompt and a 22.7K-token prompt:

| arm | short | code | 22.7K prompt |
|---|---|---|---|
| stock | `2b6a…` | `c9cf…` | `c22d…`, answers 858 |
| T=2 plumbing only (`SGLANG_QWEN38_LOOP_DEBUG=skip_passes`) | = stock | = stock | differs in the thinking text, answers 858 |
| T=2 | differs | differs | differs, answers 858 |
| T=2, W4A8 prefill off | = T=2 | = T=2 | 62 vs 63 tokens, answers 858 |
| T=3 | differs | differs | differs, answers 858 |

So the loop plumbing alone reproduces stock at decode and on short prefills, the adapter changes outputs at
decode and on both prefill paths, and the W4A8 prefill route carries the delta (it differs from the W4A16
route only as it does on stock). The plumbing-only arm is not bit-exact on an 8192-row prefill chunk (the cut
and resume of the residual moves fp16 rounding); the answer holds.

## Speed (natural text, cache flushed per point, 100 output tokens)

| arm | 1K | 33K | 260K tok/s | cold TTFT at 260K |
|---|---|---|---|---|
| stock, no draft | 86.2 | 80.9 | 58.4 | 146 s |
| T=2 plumbing only | 85.6 | 80.2 | 57.6 | 149 s |
| T=2 | 61.3 | 57.7 | 42.7 | 192 s |
| T=3 | 49.0 | 46.2 | 34.6 | 234 s |

T=2 decodes at 0.71x and T=3 at 0.57x (R9700's unfused pass: 0.6x at T=2). The shipped `qwen38` runs its MTP
head (194 / 113 / 80 tok/s); the loop serves without a draft.

## Quality gate (one session, workers 1)

| arm | MMLU-57 | HumanEval-30 | needle 1K / 131K / 250K |
|---|---|---|---|
| stock, no draft | 54 | 29 | 9/9 |
| T=2 | 52 | 29 | 9/9 |

Receipts: `validate.log`, `bench-*.json`, `benchmarks/quality/qwen38-loop-{stock,t2}.json`.

## SWE-bench Lite pairs (omp, 24 instances, stock vs T=2, no draft on either arm)

The 24 instances of the Qwen4 pairs in two batches of 12, stock re-run in each batch, all four cells through
the leak audit (`ok`), no rollout error.

| | stock | T=2 | paired test |
|---|---|---|---|
| resolved | 12/24 | 12/24 | 11 by both, 1 only stock, 1 only T=2 (McNemar p = 1.0) |
| tool calls, total (median) | 1,364 (57) | 1,017 (38) | fewer in 14, more in 9; Wilcoxon p = 0.07 |
| turns, total | 1,293 | 956 | fewer in 15, more in 8; p = 0.04 |
| reasoning tokens, total (median) | 949K (28.6K) | 622K (20.2K) | fewer in 18, more in 6; p = 0.003 |
| output tokens, total | 1,145K | 749K | fewer in 19, more in 5; p = 0.002 |
| rollout time, total (median) | 25,790 s (913 s) | 24,425 s (896 s) | shorter in 11, longer in 13; p = 0.88 |

- **Same score.** The loop resolves the same instances as stock.
- **Fewer tokens, same time.** T=2 writes 0.65x the reasoning tokens and makes 0.75x the tool calls, and it
  decodes at 0.71x, so an instance takes as long as on stock.
- **Against the shipped preset it loses time.** Both arms ran without a draft. The shipped `qwen38` decodes at
  1.4 to 2.2x the no-draft speed with its MTP head, which the loop cannot use.
- **Not measured:** how far two stock runs differ in tokens on these 24 instances. Each batch has one stock
  run, so the token difference is a paired result on one draw per arm.

Verdict: `QWEN38_LOOP` stays opt-in. No resolution gain, no time gain, a quarter less KV pool (549K to 397K
tokens). Receipts: `swe-b1-shape.json`, `swe-b2-shape.json`, `swe-pooled.json`; cells
`evals/swebench/runs/qwen38-omp-lb{1,2}-t{1,2}`.
