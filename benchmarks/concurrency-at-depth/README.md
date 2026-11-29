# Experiment 10: a second request during a deep session, 2026-11-28 / 29

What a side request does to one long conversation on the 2x3090 rig. Each preset ran as shipped on the harness port,
in two regimes:
- **queued**: MAX_RUNNING 1, as shipped and as the production endpoint runs.
- **overlap**: `--max-running 2`, with bs-2 decode graphs and prefill graphs off where a preset has them.

Spec: [experiments/10](../../experiments/10-concurrency-at-depth-radix.md). Instrument: `scripts/bench/concurrency_at_depth.py`.

Method:
- The deep session is a natural-text document (`haystack-platypus.txt`) whose message prefix is byte-identical
  across turns. Every warm gate below was a cache hit.
- Per cell, a 512-token deep decode runs (`ignore_eos`). One second in, a side request of I random-word tokens is
  sent, with a 64-token answer.
- The next deep turn then measures survival: the deep prefix counts as kept when at least 90 % of it is cached.
  Otherwise that turn is the re-prefill, and its first-token time is the cost.
- For gemma4-31b (MTP draft) and Inkling (DSpark draft), one stream chunk carries one verify cycle's tokens, so their
  inter-token times are per cycle.

| preset | KV pool (tokens) | warm deep TTFT at the deepest point | cold re-prefill there |
|---|---|---|---|
| gemma4-31b | 284,572 full + 14,228 SWA | 0.19 s (250K) | 286 s |
| coder-30b | 501,744 | 0.07 s (250K) | 161 s |
| devstral | 346,385 | 0.05 s (190K) | 121 s |
| inkling2-mini | 273,429 full + 27,342 SWA (DSpark, MEM 0.82) | 0.17 s (250K) | 106 s |

## Findings

1. **As shipped, a side request never slows the deep stream.** Its median inter-token time stays within 1 % of solo.
   The side request waits for the rest of the deep turn plus its own prefill: 2.3 to 9.5 s for 1K tokens, 6.5 to
   20.4 s for 32K.
2. **The deep prefix survives every side request up to 32K, at every depth, on three of the four presets.**
   Inkling at 250K + 32K exceeds its pool and loses the whole prefix in both regimes. The next turn caches 0 tokens
   and re-prefills for 107 s.
3. **At max-running 2, the side request starts at once, but the deep stream freezes for nearly its whole prefill.**
   A 1K side request answers in 0.1 to 0.6 s. During a 32K side request, the deep stream's longest gap is:
   - 4.3 s on coder-30b
   - 6.7 s on Inkling
   - 10.2 s on devstral
   - 11.8 s on gemma4-31b

   A 131K side request froze devstral's deep stream for 68 s. Chunked prefill runs ahead of the decode batch. While
   both requests decode, the deep stream's inter-token time rises 0 to 25 %.
4. **Mixed chunked prefill only shortens the freeze** (devstral at 190K, overlap):
   - 32K side request: longest gap 10.2 → 3.6 s, side TTFT 11.3 → 13.5 s.
   - 1K and 8K: gaps lengthen, 236 → 408 ms and 1,425 → 1,745 ms.
   - The deep stream then gets one token per prefill chunk instead of none.
   - gemma4-31b can't use it: its assistant draft resolves to `FROZEN_KV_MTP`, and upstream turns mixed chunk off
     for that algorithm.
5. **The wall** (overlap, deepest point, side requests past the pool). The scheduler neither retracts the deep request
   nor crashes. It holds the side request until the deep turn finishes (deep stream untouched, as in queued). Then it
   evicts the deep prefix from the least-recently-used end:
   - devstral (full attention) keeps the rest: at 190K + 164K, 9.8K tokens are evicted and re-prefilled in 9.8 s.
   - The hybrid presets lose the whole prefix, because a hybrid cache entry is usable only with its SWA window and
     state checkpoint intact:
     - gemma4-31b at 250K + 64K or + 131K: 285 s re-prefill
     - Inkling at 250K + 32K: 107 s
   - coder-30b's wall is out of reach within the 262K per-request cap: 250K + 250K fits its 501,744-token pool.
6. **The cost of one eviction is the cold prefill**: 106 to 286 s at the deepest point against 0.05 to 0.19 s warm.

**Ops rule** (`scripts/serve_production.sh` header, rules-for-agents.md):
- The endpoint is single-session-safe at MAX_RUNNING 1. A side request waits for the deep turn and costs it nothing.
- Keep the deep context plus the largest side request under the KV pool. Past it, a hybrid model (gemma4-31b,
  Inkling) loses the whole cached conversation: a 107 to 285 s re-prefill.
- For one deep session, don't raise max-running for its side calls. It answers them sooner, but freezes the deep
  stream for each one's whole prefill (11.8 s per 32K on gemma4-31b).
- Agent teams are a different workload: many omp subagents at 35 to 60K tokens each, running at once. R9700's
  fan-out guide serves those from Inkling with 32 slots (`evals/fanout`); one slot queues every subagent.

Not run: step 8's 059 top-k cell. gemma4-31b has shipped the MTP draft since 2026-11-16, and the top-k hook is no
longer its production configuration.

Fixes found along the way:
- The deep and solo decodes now set `ignore_eos`; the smoke's deep decode stopped at EOS after 13 tokens. coder-30b's
  queued cells re-ran on the fixed instrument.
- The 32K side-request text is now built before the deep decode starts.
- Patch 101: `/flush_cache` returned HTTP 500 on devstral. The Llava processor wrapper never ran the base `__init__`.
- Patch inkling2-main/001: Inkling's bs-2 verify graph failed capture, from a host-built block table. Tables are now
  built on device for uniform verify lengths.

## Per-preset cells

Columns: side request TTFT; the deep prefix after the side request; the deep stream's longest gap during an overlap
side request; the deep stream's median inter-token time, solo and while both decode.

#### gemma4-31b

| depth | side request | queued: side TTFT | queued: deep prefix | overlap: side TTFT | overlap: deep stall | overlap: deep ITL solo → co-decode | overlap: deep prefix |
|---|---|---|---|---|---|---|---|
| 66K | 1K | 2.65 s | kept | 0.57 s | 488 ms | 24.4 → 26.7 ms (+9 %) | kept |
| 66K | 8K | 4.47 s | kept | 2.63 s | 1,386 ms | 24.4 → 28.6 ms (+17 %) | kept |
| 66K | 32K | 14.58 s | kept | 12.97 s | 11,664 ms | 24.5 → 29.9 ms (+22 %) | kept |
| 131K | 1K | 3.67 s | kept | 0.55 s | 495 ms | 28.9 → 31.4 ms (+9 %) | kept |
| 131K | 8K | 5.48 s | kept | 2.67 s | 1,403 ms | 28.8 → 32.9 ms (+14 %) | kept |
| 131K | 32K | 15.07 s | kept | 13.10 s | 11,767 ms | 28.8 → 36.0 ms (+25 %) | kept |
| 205K | 1K | 3.66 s | kept | 0.58 s | 504 ms | 33.7 → 36.5 ms (+8 %) | kept |
| 205K | 8K | 6.49 s | kept | 2.67 s | 1,409 ms | 33.7 → 37.9 ms (+12 %) | kept |
| 205K | 32K | 16.34 s | kept | 13.13 s | 11,800 ms | 33.7 → 42.2 ms (+25 %) | kept |
| 250K | 1K | 3.80 s | kept | 0.58 s | 509 ms | 36.8 → 39.3 ms (+7 %) | kept |
| 250K | 8K | 6.73 s | kept | 2.69 s | 1,414 ms | 36.7 → 40.8 ms (+11 %) | kept |
| 250K | 32K | 16.75 s | kept | 13.15 s | 11,822 ms | 36.7 → 45.1 ms (+23 %) | kept |

Cold vs warm deep TTFT, as shipped (the cost of an eviction): 66K 33 s cold / 0.09 s warm, 131K 95 s cold / 0.12 s warm, 205K 201 s cold / 0.18 s warm, 250K 286 s cold / 0.19 s warm

#### coder-30b

| depth | side request | queued: side TTFT | queued: deep prefix | overlap: side TTFT | overlap: deep stall | overlap: deep ITL solo → co-decode | overlap: deep prefix |
|---|---|---|---|---|---|---|---|
| 66K | 1K | 2.29 s | kept | 0.18 s | 121 ms | 6.2 → 7.1 ms (+14 %) | kept |
| 66K | 8K | 2.83 s | kept | 0.67 s | 582 ms | 6.2 → 7.2 ms (+16 %) | kept |
| 66K | 32K | 6.47 s | kept | 4.33 s | 4,213 ms | 6.2 → 7.8 ms (+24 %) | kept |
| 131K | 1K | 3.39 s | kept | 0.09 s | 53 ms | 8.4 → 9.5 ms (+13 %) | kept |
| 131K | 8K | 3.95 s | kept | 0.67 s | 587 ms | 8.4 → 9.4 ms (+11 %) | kept |
| 131K | 32K | 7.61 s | kept | 4.37 s | 4,245 ms | 8.4 → 9.8 ms (+16 %) | kept |
| 205K | 1K | 4.57 s | kept | 0.10 s | 55 ms | 10.8 → 11.8 ms (+9 %) | kept |
| 205K | 8K | 5.15 s | kept | 0.68 s | 590 ms | 10.8 → 11.6 ms (+8 %) | kept |
| 205K | 32K | 8.82 s | kept | 4.39 s | 4,269 ms | 10.8 → 12.4 ms (+15 %) | kept |
| 250K | 1K | 5.41 s | kept | 0.10 s | 57 ms | 12.4 → 13.4 ms (+8 %) | kept |
| 250K | 8K | 6.00 s | kept | 0.68 s | 597 ms | 12.4 → 13.3 ms (+7 %) | kept |
| 250K | 32K | 9.71 s | kept | 4.44 s | 4,308 ms | 12.4 → 13.8 ms (+11 %) | kept |

Cold vs warm deep TTFT, as shipped (the cost of an eviction): 66K 14 s cold / 0.06 s warm, 131K 47 s cold / 0.06 s warm, 205K 109 s cold / 0.06 s warm, 250K 161 s cold / 0.07 s warm

#### devstral

| depth | side request | queued: side TTFT | queued: deep prefix | overlap: side TTFT | overlap: deep stall | overlap: deep ITL solo → co-decode | overlap: deep prefix |
|---|---|---|---|---|---|---|---|
| 66K | 1K | 6.08 s | kept | 0.41 s | 313 ms | 13.3 → 13.3 ms (+0 %) | kept |
| 66K | 8K | 8.21 s | kept | 2.46 s | 1,420 ms | 13.3 → 13.8 ms (+4 %) | kept |
| 66K | 32K | 16.98 s | kept | 11.24 s | 10,174 ms | 13.3 → 15.3 ms (+15 %) | kept |
| 131K | 1K | 7.88 s | kept | 0.33 s | 235 ms | 16.9 → 17.3 ms (+3 %) | kept |
| 131K | 8K | 10.02 s | kept | 2.47 s | 1,420 ms | 16.9 → 17.2 ms (+2 %) | kept |
| 131K | 32K | 18.83 s | kept | 11.31 s | 10,221 ms | 16.9 → 18.7 ms (+11 %) | kept |
| 164K | 1K | 8.71 s | kept | 0.33 s | 235 ms | 18.5 → 18.9 ms (+2 %) | kept |
| 164K | 8K | 10.86 s | kept | 2.46 s | 1,421 ms | 18.5 → 19.0 ms (+3 %) | kept |
| 164K | 32K | 19.66 s | kept | 11.32 s | 10,240 ms | 18.5 → 20.3 ms (+10 %) | kept |
| 190K | 1K | 9.46 s | kept | 0.34 s | 236 ms | 19.9 → 20.3 ms (+2 %) | kept |
| 190K | 8K | 11.60 s | kept | 2.47 s | 1,425 ms | 19.9 → 20.5 ms (+3 %) | kept |
| 190K | 32K | 20.44 s | kept | 11.34 s | 10,243 ms | 19.9 → 21.6 ms (+8 %) | kept |

Cold vs warm deep TTFT, as shipped (the cost of an eviction): 66K 26 s cold / 0.04 s warm, 131K 69 s cold / 0.04 s warm, 164K 96 s cold / 0.04 s warm, 190K 121 s cold / 0.05 s warm

#### inkling2-mini

| depth | side request | queued: side TTFT | queued: deep prefix | overlap: side TTFT | overlap: deep stall | overlap: deep ITL solo → co-decode | overlap: deep prefix |
|---|---|---|---|---|---|---|---|
| 66K | 1K | 3.71 s | kept | 0.34 s | 270 ms | 25.8 → 29.6 ms (+15 %) | kept |
| 66K | 8K | 4.54 s | kept | 1.81 s | 1,090 ms | 25.7 → 29.8 ms (+16 %) | kept |
| 66K | 32K | 9.50 s | kept | 7.40 s | 6,672 ms | 25.8 → 30.1 ms (+17 %) | kept |
| 131K | 1K | 3.79 s | kept | 0.33 s | 246 ms | 27.9 → 32.0 ms (+14 %) | kept |
| 131K | 8K | 5.15 s | kept | 1.84 s | 1,096 ms | 27.9 → 32.1 ms (+15 %) | kept |
| 131K | 32K | 11.07 s | kept | 7.43 s | 6,688 ms | 28.0 → 31.9 ms (+14 %) | kept |
| 205K | 1K | 4.07 s | kept | 0.33 s | 249 ms | 30.5 → 34.4 ms (+13 %) | kept |
| 205K | 8K | 5.82 s | kept | 1.84 s | 1,102 ms | 30.4 → 34.5 ms (+14 %) | kept |
| 205K | 32K | 9.57 s | kept | 7.46 s | 6,705 ms | 30.5 → 34.9 ms (+15 %) | kept |
| 250K | 1K | 3.89 s | kept | 0.33 s | 257 ms | 32.3 → 36.4 ms (+13 %) | kept |
| 250K | 8K | 7.30 s | kept | 1.87 s | 1,110 ms | 32.2 → 36.3 ms (+13 %) | kept |
| 250K | 32K | 13.10 s | **evicted (107 s)** | 11.10 s | 129 ms | 32.2 → 32.4 ms (+1 %) | **evicted (107 s)** |

Cold vs warm deep TTFT, as shipped (the cost of an eviction): 66K 16 s cold / 0.10 s warm, 131K 41 s cold / 0.11 s warm, 205K 78 s cold / 0.13 s warm, 250K 106 s cold / 0.17 s warm

## Mitigation and wall cells (overlap)

| preset, depth | side request | config | side TTFT | deep stream's longest gap | deep prefix after |
|---|---|---|---|---|---|
| devstral, 190K | 1K | max-running 2 | 0.34 s | 236 ms | kept |
| devstral, 190K | 1K | + `--enable-mixed-chunk` | 0.48 s | 408 ms | kept |
| devstral, 190K | 8K | max-running 2 | 2.47 s | 1,425 ms | kept |
| devstral, 190K | 8K | + `--enable-mixed-chunk` | 3.07 s | 1,745 ms | kept |
| devstral, 190K | 32K | max-running 2 | 11.34 s | 10,243 ms | kept |
| devstral, 190K | 32K | + `--enable-mixed-chunk` | 13.52 s | 3,587 ms | kept |
| devstral, 190K | 131K | max-running 2 | 69.1 s | 67,922 ms | kept |
| devstral, 190K | 164K | max-running 2 (past the pool) | 105.2 s (waits for the deep turn) | 59 ms | 180,224 of 190,031 cached: 9.8 s re-prefill |
| gemma4-31b, 250K | 64K | max-running 2 (past the pool) | 36.7 s (waits for the deep turn) | 39 ms | evicted: 0 cached, 285 s re-prefill |
| gemma4-31b, 250K | 131K | max-running 2 (past the pool) | 97.8 s (waits for the deep turn) | 72 ms | evicted: 0 cached, 285 s re-prefill |

Receipts: `<preset>/d<D>-i<I>-<regime>.json` and `summary-<regime>.json`, plus `pool-<regime>.txt` with the
server's pool lines. Mitigation and wall cells live in `devstral/mixed-chunk/`, `devstral/wall/` and
`gemma4-31b/wall/`.
