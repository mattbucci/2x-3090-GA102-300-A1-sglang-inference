# 19 · 3090-S · The Qwen3.8 DSpark draft on `qwopus38`

From the M4 (cross-team note, M4 `9e695c9`, patch 065, M4 issue #29). Kind: experiment. Box: 3090-box.
Effort: one boot per arm, about an hour.

## Why

`qwopus38` falls through to the `qwen38` block, so `SPEC_DECODE=1` already loads the Qwen3.8 DSpark draft
for it, but its numbers here are plain decode (80 → 58 tok/s). The draft was trained on stock Qwen3.8; on
the M4 the Qwopus fine-tune accepts it nearly as often:

| M4, 4-bit MLX, two drafts per step | Qwen3.8-27B plain → draft | Qwopus plain → draft |
|---|---|---|
| prose, greedy | 14.3 → 21.3 tok/s | 14.3 → 20.3 |
| code, greedy | 13.9 → 28.0 | 14.1 → 26.6 |
| prose, sampling defaults | 14.0 → 20.2 | 14.1 → 19.3 |
| code, sampling defaults | 14.2 → 28.2 | 14.2 → 27.1 |

Six prompts of 200 tokens (M4 `scripts/bench/draft_mix_decode.py`), receipts in the M4 repo under
`benchmarks/perf/2026-11-29/qwen38-dspark/`. Qwopus keeps 122 to 125 of about 150 drafted tokens on code.

Two M4 findings that may not carry over: a verify row costs the dense 27B 15 to 48 ms against 68 ms for a
plain step there, so two drafts per step beat the block's eight (26.1 against 15.6 tok/s at 1K); and a
wrong draft on the DeltaNet layers is rolled back by recomputing the kept rows' state, not by replaying
them with the next forward.

## What to run

1. `SPEC_DECODE=1 scripts/launch.sh qwopus38`; the decode ladder at 1K / 32K / 131K / 256K against the
   plain preset, and the capability gates.
2. If it holds at depth as `qwen38`'s does, note it next to the `qwen38` opt-in.

## Deliverable

Draft and plain tok/s per depth for `qwopus38`, accept length, and whether the opt-in applies to both
presets.
