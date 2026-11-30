# Inkling-2-Mini DSpark verify widths and the cost policy on 2x3090 (port of R9700 patch 148, 2026-11-30)

fp8 e5m2 KV default, one slot, cold natural-text bench, 256-token outputs, every cycle logged (`gate.log`).
Each cell: tok/s, tokens a cycle, cycle time.

| drafts verified | 1K | 32K | 131K | 250K |
|---|---|---|---|---|
| 7 (shipped; adaptive unset) | 302.3, 4.57, 15.1 ms | 153.1, 2.44, 15.9 ms | 131.1, 2.33, 17.8 ms | 114.9, 2.33, 20.3 ms |
| 5 | 308.1, 4.41, 14.3 ms | 151.4, 2.29, 15.1 ms | 160.8, 2.78, 17.3 ms | 113.0, 2.21, 19.5 ms |
| 3 | 238.4, 3.20, 13.4 ms | 161.8, 2.33, 14.4 ms | 139.0, 2.25, 16.2 ms | 113.6, 2.12, 18.6 ms |
| 2 | 209.3, 2.72, 13.0 ms | 149.4, 2.08, 13.9 ms | 120.2, 1.91, 15.9 ms | 112.3, 2.05, 18.2 ms |
| cost policy over 3 / 5 / 7 | 302.1, 4.57, 15.1 ms | 152.6, 2.44, 15.9 ms | 131.3, 2.31, 17.8 ms | 113.7, 2.12, 18.6 ms |

- A narrower verify is cheaper per cycle at every depth (3 drafts: 1.7 ms off at 250K, 5: 0.8 ms) and yields fewer
  tokens a cycle by about the same fraction, so tok/s at depth stays within the sample's spread (112 to 115 at 250K).
  At 1K, where the draft is accepted 4.6 tokens deep, 3 drafts cost 21 % and 2 cost 31 %.
- The cost policy holds 7 where acceptance is high and moves to 3 at 250K; it never loses and does not gain. Same
  verdict as R9700's: opt-in, not a default.
- The unset arm reproduces the shipped build's cycle counts (56 / 105 / 110 / 110); greedy chat texts differ from it on
  2 to 6 lines at widths 5 to 2 (a different verify width rounds differently) and on none under the cost policy.
- T=1, 1,000 samples at 3 drafts against the plain receipt: chi2 3.5 / 3.5 / 6.4 on the first 1 / 2 / 3 words against
  5 % limits 5.99 / 5.99 / 9.49.
- `INKLING_TEAM=32` (the 146-style tier, whose width-1 graphs now capture only their own batch sizes): fan-out eval
  24/24 in 415 s; free memory after capture 2.12 GB.

Configs: `INKLING_ADAPTIVE='{"1":{"candidate_steps":[3]}}'` fixes a width;
`'{"policy":"cost","row_cost":0.05,"ema_alpha":0.05,"switch_margin":0.05,"1":{"candidate_steps":[3,5,7]}}'` is the cost policy.

## One-token verifies on the decode kernel's row tile (the Ampere equivalent of R9700 patch 147)

R9700's 147 switches their RDNA4 route off for width-1 verifies so those run the decode rows. Here a batch of one-token
extends (the no-draft tier) went through the grouped extend kernel on a 32-row tile holding one token's 3 rows per KV
head; it now uses 16 rows, as the decode kernel does (`SGLANG_INKLING2_AMPERE_W1_TILE=0` restores 32).

Kernel, fp8 KV, one rank, 30K keys per request (`one_token_tile_kernel_bench.py`): 24 requests 2.00 -> 1.38 ms on a global
layer and 106 -> 72 us on a windowed one; 31 requests 2.57 -> 1.77 ms and 134 -> 89 us.

Served on `INKLING_TEAM=32`, total tok/s, tile on / off / on (`one-token-tile-concurrency.log`):

| requests | short prompts (`conc.py`) | about 11K tokens of context each (`conc_ctx.py`) |
|---|---|---|
| 16 (drafting, tile not in play) | 702 / 700 / 695 | 774 / 787 / 779 |
| 24 (no-draft tier) | **1,089** / 1,071 / **1,103** | **881** / 788 / **892** |
| 31 (no-draft tier) | **1,256** / 1,219 / **1,250** | pool overflow (31 x 12K exceeds the 369K pool: cached 0.34 to 0.96) |

+2 to 3 % with short prompts (R9700 measured +2.7 %), +12 to 13 % once each request holds real context, because the
attention share of a step grows with it. On 2026-11-29 the same 24-request short-prompt cell read 752 (tier) and 799
(plain); the rest of that gap is the fused prologue, the int32 slot tables and fp8 KV.
