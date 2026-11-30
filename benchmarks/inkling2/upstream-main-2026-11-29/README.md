# Inkling-2-Mini on upstream SGLang main, with Triton kernels for the torch fallbacks (2026-11-29)

The `inkling2-mini` preset moved from the PR #51926 tree (`/data/sglang-main-inkling`, env `sglang-main`) to upstream
main `884b0b9` (worktree `/home/letsrtfm/sglang-main-1129`, env `sglang-main-1129`) with patches
`inkling2-main/001-005`. 001 now replaces the CuTe-DSL rms_norm / qk_l2_clip / attn_res, which ran as torch ops on
Ampere, with one Triton launch each. 005 is R9700 patch 146 (DSpark no-draft tier, opt-in).

## Decode and cold TTFT (natural prompts, 256-token outputs, cache flushed per point)

| ctx (actual) | plain, torch fallbacks | plain, Triton + fused prologue | DSpark, torch fallbacks | DSpark, Triton + fused prologue | R9700 (plain / DSpark) |
|---|---|---|---|---|---|
| 1K (932) | 64.9 | **120.4** | 199.7 | **326.4** | 80.0 / 125.2 (27 tokens) |
| 32K (32,147) | 61.6 | **110.1** | 111.7 | **152.6** | |
| 131K (134,095) | 53.8 | **86.8** | 95.8 | **132.5** | |
| 250K (253,134) | 46.6 | **69.1** | 83.7 | **95.5** | 51.9 / 70.5 (237K) |

With the deep tile and fp8 e5m2 KV (below, the preset default) the 250K row is 84.8 plain and 112.1 with DSpark.

Cold TTFT, torch → Triton: 7.2 → 5.5 s at 32K, 42.4 → 35.2 s at 131K, 108.4 → 94.3 s at 250K. Receipts `plain.json`,
`dspark.json` (torch fallbacks), `fused-plain-cold.json`, `fused-dspark-cold.json`, `fused-ab-cold.log`.

**Correction.** The first Triton receipts (`triton-plain.json`, `triton-dspark.json`) and the first fused-decode run
were taken on servers started with `--admin-api-key` (for the profiler). Those servers rejected the bench's
`/flush_cache`, so the 131K point reused 32,128 cached tokens and the 250K point 134,080: their TTFT (29.9 s, 59.4 s)
is a partial cache hit, and their DSpark samples follow a different accepted path. `bench_long_context.py` now raises
when the flush is rejected and takes `ADMIN_API_KEY`. Plain decode is the same either way.

## Fused prologue (rounds 2 and 3)

Upstream's one-kernel `_decode_prologue` replaces about 10 launches per layer visit. Round 2 used it for decode;
round 3 also for the DSpark target verify. Same session, cold, every verify cycle logged, each arm run twice with
identical results (`fused-ab-cold.log`):

| ctx | decode only: tok/s, tokens a cycle, cycle | decode + verify: tok/s, tokens a cycle, cycle |
|---|---|---|
| 1K | 325.5, 5.02, 15.4 ms | 326.3, 4.83, 14.8 ms |
| 32K | 145.6, 2.46, 16.9 ms | 152.5, 2.44, 16.0 ms |
| 131K | 122.3, 2.46, 20.1 ms | 132.3, 2.59, 19.5 ms |
| 250K | 100.3, 2.46, 24.6 ms | 95.5, 2.29, 23.9 ms |

The verify prologue saves 0.6 to 0.9 ms a cycle at every depth. The tok/s of one 256-token sample also moves with
the accepted path (the fused kernel rounds differently): 99 against 104 cycles at 131K, 112 against 104 at 250K.
Over HumanEval-30 the acceptance is the same: 4.31 against 4.31 tokens a cycle on the 14 problems of similar
length, 4.27 against 4.20 per problem over all 30 (round 3 higher on 12). Gate on the verify build: capabilities
4/4, HumanEval 29/30, MMLU 52/57, needle 6/6, 256K reasoning 9/9 (`fused-gate.log`,
`benchmarks/quality/*inkling2-mini-fuse3-2026-11-29.json`).

## Deep tile on the global layers

A DSpark cycle at 250K (23.9 ms, `profiles/dspark-cycle-250k-fused.txt`) spends 8.6 ms in the verify attention, against
0.9 ms at 1K: the 8 global-layer visits, about 1 ms each; the rest of the cycle is flat with depth. One visit over
250K keys, one rank (`deeptile-kernel-sweep.log`, 360 configurations of tile, splits, warps, stages):

| Kernel | bf16 KV, 64 keys x 48 splits | bf16, 128 x 96 | fp8 e5m2, 64 x 48 | fp8 e5m2, 128 x 96 |
|---|---|---|---|---|
| decode, 1 token | 0.83 ms | **0.68 ms** | 0.51 ms | 0.44 ms |
| verify, 8 tokens | 0.98 ms | **0.75 ms** | 1.09 ms | 0.62 ms |

Served, cold, same instrument (`deeptile-ab-cold.log`):

| ctx | plain bf16 | plain fp8 + tile | DSpark bf16: tok/s, tokens a cycle, cycle | DSpark fp8 + tile |
|---|---|---|---|---|
| 1K | 120.0 | 118.1 | 308.7, 4.57, 14.8 ms | 314.8, 4.83, 15.3 ms |
| 32K | 111.5 | 112.4 | 155.4, 2.46, 15.8 ms | 162.5, 2.61, 16.1 ms |
| 131K | 91.2 | 98.0 | 134.6, 2.49, 18.5 ms | 122.0, 2.29, 18.7 ms |
| 250K | **75.0** (was 69.1) | 84.8 | 99.4, 2.13, **21.5 ms** (was 23.9) | 112.1, 2.46, 22.0 ms |

fp8 e5m2 KV with the tile is the preset default (user decision). The gate on it: capabilities 4/4, HumanEval 29/30,
MMLU 53/57, 256K reasoning 9/9, needle 5/6 -- the 229K cell at depth 0.1 ends at the 512-token cap without an answer.
What that cell is (`deeptile-needle-*.log`, `deeptile-needle-budget.log`):

- Only the verify tile matters with DSpark on (the decode-tile-only arm repeats the no-tile run token for token).
- 180K and 229K x 9 depths: 17/18 with the tile (that cell), 18/18 without; bf16 + tile 5/5 at 229K.
- With a 2,048-token budget the same setup answers BANANA42 after 1,766 tokens; plain decode on fp8 names the
  password within 512 tokens with or without the tile. The needle is retrieved; the model deliberates longer.
- Same inputs through both tiles (211K keys): the output moves 0.18 % (value-sum rounding, normaliser bit-identical,
  same on bf16 and fp8); fp8 KV against bf16 KV moves it 5.9 %.

Gate on bf16 + tile + DSpark (`KV_DTYPE=auto`): capabilities 4/4, HumanEval 30/30, MMLU 51/57, needle 6/6, 256K
reasoning 9/9 (`deeptile-gate.log`).

The draft's own global layer (one bidirectional visit a cycle) takes the tile too: 0.85 -> 0.72 ms on bf16 KV, 0.74 ->
0.49 ms on fp8 over 250K keys; the fp8 cycle reads 15.0 / 16.1 / 18.5 / 21.7 ms at 1K / 32K / 131K / 250K against
15.3 / 16.1 / 18.7 / 22.0 (`deeptile-draft-layer.log`; 304.6 / 153.0 / 126.9 / 117.9 tok/s on that run's accepted path).

## Cold prefill: the long-extend tile and int32 slot tables

A cold prefill chunk about 100K tokens in takes 1.58 s; 1.04 s of it is attention, nearly all in the 8 global-layer
visits at 121 ms each (the 40 windowed visits take 1 ms each; `profiles/prefill-chunk-100k-fp8.txt`). Two changes:

- **Tile.** A 4096-token chunk reading the whole prefix is compute-bound: 128-key tiles with 3 pipeline stages, 64
  rows on 8 warps (bf16 KV) or 32 rows on 4 warps (fp8 KV). Per rank over 250K keys: 218 -> 158 ms (bf16), 259 ->
  173 ms (fp8); faster at every prefix from 0 (`prefill-kernel-sweep.log`, 110 configurations).
- **Slot tables as int32.** The server hands the kernels int64 slot tables. With them the tile gives its gain back
  (a chunk over 131K keys: 131 against 92 ms), the 64-row tile does not fit shared memory, and the fp8 8-token verify
  runs 0.85 against 0.62 ms over 250K keys; the decode kernel is unaffected. Cast once per forward and rail.

Served, cold, fp8 e5m2 KV (`prefill-tile.log`; the first two runs in it are the tile without the cast):

| ctx | cold TTFT before | tile, int64 tables | tile + int32 tables | DSpark cycle before -> after (same accepted path) |
|---|---|---|---|---|
| 32K | 5.7 s | 5.7 s | **5.3 s** | 16.2 -> 15.9 ms |
| 131K | 37.9 s | 37.8 s | **31.5 s** | 18.7 -> 17.8 ms |
| 250K | 103.6 s | 102.2 s | **80.8 s** | 22.0 -> 20.3 ms |

bf16 KV (`KV_DTYPE=auto`, the 64-row tile): cold TTFT 30.7 s at 131K and 77.8 s at 250K (94.3 s before), plain
119.7 / 111.3 / 90.8 / 74.7 tok/s. Fan-out eval on `INKLING_TEAM=32` with both changes: 24/24 in 414 s.

Gate: capabilities 4/4, HumanEval 30/30, MMLU 53/57, needle 6/6, 256K reasoning 9/9. A microbench of this kernel must
pass int64 tables to be worth anything; ours used int32 and predicted 20 s off before the cast existed.

## Slots and KV dtype (DSpark, window ratio 0.25, prefill graphs off)

| KV | slots | full pool (tokens) | window pool | free after capture |
|---|---|---|---|---|
| bf16 | 8 / 16 / 24 / 32 | 192,810 / 189,957 / 187,105 / 184,609 | 48,202 to 46,152 | 4.07 to 2.16 GB |
| fp8 e5m2 | 16 / 32 | 379,915 / 369,218 | 94,978 / 92,304 | 3.52 / 2.14 GB |

Patch 003's prefill graphs assume one slot (capture fails with more), so multi-slot boots disable them. fp8 e5m2
at one slot (fused decode build): 293.5 / 156.7 / 128.3 / 103.1 tok/s, cold TTFT 7.6 / 37.9 / 103.4 s, HumanEval
29/30, MMLU 54/57, needle 6/6, reasoning 9/9 (`fp8-e5m2-dspark-cold.json`, `slot-pool-sweep.log`).

## Agent team (R9700's fan-out eval: 24 omp subagents, one module each, 32 slots)

| Setting | resolved | wall | all resolved at | output tok/s | cache hit | follow-up TTFT p50 / p90 | peak pool use |
|---|---|---|---|---|---|---|---|
| 2x3090, fp8 e5m2 KV (369K pool), run 1 | 24/24 | 429 s | 362 s | 396.9 | 0.937 | 0.31 / 1.52 s | 0.47 |
| 2x3090, fp8 e5m2 KV, run 2 | 24/24 | 451 s | 406 s | 389.7 | 0.942 | 0.33 / 1.16 s | |
| 2x3090, bf16 KV (185K pool) | 23/24, no report | 1,233 s | never | 371.6 | 0.839 | 0.53 / 5.13 s | 0.95 |
| R9700, window ratio 0.25, two runs | 24/24 | 909 / 1,090 s | 822 / 596 s | 204.9 / 159.3 | 0.94 | 0.37 / 1.9 s | |

Same settings on both rigs: decode graphs to 32, window ratio 0.25, thinking stripped from the cache, DSpark with
the no-draft tier from 24 requests. With bf16 KV the pool fills (0.95), prefixes are evicted (cache hit 0.84,
follow-up TTFT up to 15.8 s) and the session ends without its report. `INKLING_TEAM=32` on the preset selects the
fp8 setting. Receipts `benchmarks/quality/fanout-inkling2-3090-s32-*.json`.

Repeated in the evening on the fp8-KV default build (`fanout-inkling2-3090-team32-fp8-*.json`): 24/24 in 525 and 423 s
(365 / 363 output tok/s), and with the deep tile off 24/24 in 517 and 505 s (231 / 296). Output tok/s here is tokens
generated over the session's wall time, so it follows how the session went (119K to 192K output tokens a run), not
serving capacity: six fp8 runs span 423 to 525 s and 231 to 397 tok/s with every module resolved. The tile shows no
effect in team mode.

## Where the step went (plain decode at 1K, 12 steps, rank 0, `profiles/`)

| | kernels a step | GPU time a step | launches under 6 us |
|---|---|---|---|
| torch fallbacks | 6,489 | 15.9 ms | 6,263 launches, 11.6 ms |
| Triton kernels | 2,165 | 9.4 ms | |
| + fused decode prologue | 1,497 | | |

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
