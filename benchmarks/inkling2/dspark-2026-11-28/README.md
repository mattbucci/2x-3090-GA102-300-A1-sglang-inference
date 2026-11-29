# Inkling-2-Mini DSpark on 2x3090 (patches 001 + 004), 2026-11-28

Natural-prompt decode (`bench_long_context.py --prompt-source natural`, 256-token outputs, cache flushed per point).
All arms ran the same day on the same tree. `-tile32` = the 32-row extend tile + decode-style splits for small
extends + the split-KV bidirectional draft attention; the arms without the suffix are the first DSpark boot.

| ctx (actual) | plain | plain-tile32 | bundled | bundled-tile32 | intuit-tile32 |
|---|---|---|---|---|---|
| 1K (932) | 65.0 | 64.9 | 180.5 | 180.0 | **199.7** |
| 32K (32,147) | 62.0 | 62.2 | 74.3 | 91.7 | **111.4** |
| 131K (134,095) | 53.8 | 54.2 | 48.4 | 82.5 | **95.4** |
| 250K (253,134) | 46.6 | 46.8 | 32.7 | 63.5 | **83.6** |

Cold TTFT, plain vs plain-tile32: 54.3 → 42.0 s at 131K, 149.5 → 107.3 s at 250K. Mean accept length from the
server's decode log: 2.82 (bundled), 3.43 (intuit). The 1K row runs 932 tokens (the natural slice is short), which
the instrument flags as a depth shortfall in every arm.

## Where the cycle went before the fixes (bundled draft, 245K prefix, torch profiler, rank 0, 12 cycles)

| kernel | ms / cycle | share |
|---|---|---|
| `_rel_bias_extend_grouped` (target verify, 48 layer visits) | 35.8 | 47 % |
| `_fwd_kernel` (Triton extend, the draft's 3 layers) | 16.5 | 22 % |
| Marlin MoE | 3.8 | 5 % |
| total cycle | 77 | |

## Verify-shaped microbench (T = 8 over a 245K prefix, one global layer visit, rank 0 shapes)

| row tile / splits | 16 | 48 | 96 |
|---|---|---|---|
| 64 rows (old default) | 4.41 ms | 4.25 ms | 3.98 ms |
| 32 rows | 1.12 ms | 0.98 ms | 0.88 ms |
| decode, T = 1 | 0.87 ms | | |

32 rows win from an 8-token verify (4.0×) to a 4096-token prefill chunk at a 245K prefix (222 vs 383 ms with the
128-row tile, 1.7×). The 64- and 128-row tiles are register-bound on GA102. Splits alone change little.

Draft attention: the draft forward is a `TARGET_VERIFY` batch (prefix rails + an 8-token block). On Triton's
extend kernel it ran 12 programs for 12 heads with no split-KV. The `bidir` mode of the split-KV kernel serves it
with FA4's block-anchored window (reference test exact in fp32).

Receipts: `plain.json`, `plain-tile32.json`, `bundled.json`, `bundled-tile32.json`, `intuit-tile32.json`.

## Gate, as shipped (patches 001-004, intuit draft, MEM 0.82)

| Check | Result | Reference |
|---|---|---|
| KV pool | 273,429 tokens (>= the 262,144 window) | 257,987 at MEM 0.80 |
| Capabilities (basic / tool call / thinking / vision) | 4/4 | 4/4 |
| HumanEval-30, 4096-token budget, per problem | **30/30** | 29/30 plain (HumanEval/1 now finishes) |
| MMLU-57, 4096-token budget | 51/57 | 53/57 (11-22); 50-53 across today's arms |
| Natural-haystack needle, 131K + 229K labels x 0.1 / 0.5 / 0.9 | 6/6 (177K / 211K actual) | 6/6 (11-22) |
| 256K reasoning probe (multikey / vartrack / aggregate) | 9/9 to 255,076 actual tokens | 100 % to 255K (11-22) |
| Plain TTFT, warm, 1K / 32K | 0.27-0.29 s / 7.18 s | 0.29 s / 8.06 s |

- The first capability run failed `basic` on a timeout: the first sampled request (temperature 0.7) compiles the
  DSpark sampled-acceptance path through torch inductor, about 2 minutes, before it is scheduled. The compile is
  cached (`~/.cache/sglang/inductor`); a fresh boot passed 4/4 in 9.3 s.
- Greedy outputs differ from the plain build after their opening tokens (verify scores 8 tokens per pass through
  the extend kernel; the experiment-13b alignment class). Scores sit inside today's arm-to-arm spread.
- Tripwire: `inkling2-mini-spec` armed (natural text, 32K 109.9 / deep 112.5 tok/s; spec points are content-
  dependent, a regression guard rather than a headline); the plain arm runs with `SPEC_DECODE=0`.

Receipts: `benchmarks/quality/inkling2-mini-dspark-2026-11-28.json` (MMLU + needle),
`reason256k-inkling2-mini-dspark-2026-11-28.json`, `humaneval30-4096-inkling2-mini-dspark-2026-11-28.json`.

