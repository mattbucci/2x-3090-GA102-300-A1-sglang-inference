# Google's assistant drafts on gemma4 (26B), gemma4-12b and gemma4-21b-reap: a loss on GA102 (2026-11-30)

The M4 rig gains from the assistant on the 26B (62 -> 75 tok/s). Here, cold natural text, 256-token outputs, every
cycle logged (`ab.log`); tok/s at 1K / 32K / 131K / 250K actual:

| preset | plain | + assistant (5 steps, 6 verified) | tokens a cycle |
|---|---|---|---|
| `gemma4` (26B MoE) | 223.8 / 198.6 / 151.1 / 115.3 | 130.8 / 103.1 / 68.3 / 52.3 | 4.2 / 3.6 / 2.9 / 2.9 |
| `gemma4-12b` | 146.2 / 135.8 / 116.2 / 98.0 | 138.4 / 100.9 / 165.6 / 46.3 | 2.8 / 2.3 / 5.2 / 1.9 |
| `gemma4-21b-reap` (26B assistant) | 220.0 / 205.2 / 176.0 / 148.6 | 93.2 / 83.4 / 71.2 / 55.0 | 2.9 / 2.7 / 2.7 / 2.5 |

Acceptance is fine; the cycle is not. On the 26B a plain step is 4.5 ms after the November kernel work (Triton int4
MoE configs + GEMV, the tied INT8 head, the decode tile) and one draft + verify cycle costs 31.6 ms at 1K, seven plain
steps for 4.2 tokens. `gemma4-31b`, a dense model with a 14 ms plain step, is where the assistant pays (and ships).
The presets stay plain. The lever, if wanted, is the multi-row verify through the int4 MoE.
