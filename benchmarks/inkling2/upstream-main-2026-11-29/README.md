# Inkling-2-Mini on upstream SGLang main, with Triton kernels for the torch fallbacks (2026-11-29)

The `inkling2-mini` preset moved from the PR #51926 tree (`/data/sglang-main-inkling`, env `sglang-main`) to upstream
main `884b0b9` (worktree `/home/letsrtfm/sglang-main-1129`, env `sglang-main-1129`) with patches
`inkling2-main/001-005`. 001 now replaces the CuTe-DSL rms_norm / qk_l2_clip / attn_res, which ran as torch ops on
Ampere, with one Triton launch each. 005 is R9700 patch 146 (DSpark no-draft tier, opt-in).

## Decode and cold TTFT (natural prompts, 256-token outputs, cache flushed per point)

| ctx (actual) | plain, torch fallbacks | plain, Triton | DSpark, torch fallbacks | DSpark, Triton | R9700 (plain / DSpark) |
|---|---|---|---|---|---|
| 1K (932) | 64.9 | **108.5** | 199.7 | **307.4** | 80.0 / 125.2 (27 tokens) |
| 32K (32,147) | 61.6 | **100.1** | 111.7 | **152.8** | |
| 131K (134,095) | 53.8 | **80.3** | 95.8 | **111.8** | |
| 250K (253,134) | 46.6 | **65.0** | 83.7 | **111.2** | 51.9 / 70.5 (237K) |

Cold TTFT, torch → Triton: 7.2 → 5.4 s at 32K, 42.4 → 29.9 s at 131K, 108.4 → 59.4 s at 250K; mean accept length
3.73 → 3.96. The torch-fallback columns on upstream main match the PR tree's receipts of 2026-11-28 within 1 %.
Receipts `plain.json`, `dspark.json`, `triton-plain.json`, `triton-dspark.json`.

## Where the step went (plain decode at 1K, 12 steps, rank 0, `profiles/`)

| | kernels a step | GPU time a step | launches under 6 us |
|---|---|---|---|
| torch fallbacks | 6,489 | 15.9 ms | 6,263 launches, 11.6 ms |
| Triton kernels | 2,165 | 9.4 ms | |

A layer visit (48 a token) issued 144 kernels: each fallback call expanded to 9 to 25 small torch ops (casts,
squares, means, rsqrt, einsum, softmax, copies). The weight-reading kernels (Marlin MoE 1.7 ms, the LM head's 0.53 ms
GEMV, cuBLAS GEMV/GEMM about 1.8 ms) are close to the bandwidth floor. R9700's single-request lead (80 against 65
tok/s plain) came from the same place: their patches 134 and 137 fuse these ops on gfx1201.

## Gate (Triton build, DSpark as shipped, MEM 0.82)

| Check | Triton build | Torch fallbacks, upstream main | PR tree, 2026-11-28 |
|---|---|---|---|
| Capabilities | 4/4 | 4/4 | 4/4 |
| HumanEval-30, 4096 budget, DSpark / plain | **30 / 30** | 27 / 29 | 30 / 29 |
| MMLU-57, 4096 budget | 53/57 | 53/57 | 51/57 |
| Natural needle, 131K + 229K labels x 0.1 / 0.5 / 0.9 | **6/6** | 6/6 (see below) | 6/6 |
| 256K reasoning probe | 9/9 to 255,076 tokens | 9/9 | 9/9 |

- The first torch-fallback needle run scored 3/6: the 229K cells were HTTP 400s. Upstream reworded the context-length
  error, so `eval_and_chart.needle_eval` stopped shrinking an over-long prompt. The regex now reads both new wordings;
  with it, those cells pass 3/3 (`needle229-torch-fallbacks-fixed-eval.json`).
- HumanEval DSpark 30 (11-28) against 27 (11-29) is not the upgrade. The PR tree run today gives the same 27, with
  identical failures and token counts (`he-old-tree-dspark-2026-11-29.json`), and so does the PR tree with the
  11-28 kernel file (`he-old-tree-prefix-kernel-2026-11-29.json`). Same code, same server arguments (586 fields)
  and the same harness differ by day but not by boot within a day. Problems that finish near the budget flip:
  HumanEval/10 took 4,060 of 4,096 tokens on 11-28.

Quality receipts: `benchmarks/quality/inkling2-mini-up1129{,-triton}-2026-11-29.json`,
`reason256k-inkling2-mini-up1129{,-triton}-2026-11-29.json`,
`humaneval30-4096-inkling2-mini-up1129{,-triton-plain,-triton-dspark}-2026-11-29.json`.

## Concurrency (patch 005)

See `concurrency-no-draft-tier.json`: DSpark beats plain through 12 requests and ties at 16; the no-draft tier from
24 requests is the best measured envelope on GA102. T=1 distributions over 1,000 samples match plain. Opt-in through
`INKLING_ADAPTIVE=1` (MAX_RUNNING 1 never reaches it).
