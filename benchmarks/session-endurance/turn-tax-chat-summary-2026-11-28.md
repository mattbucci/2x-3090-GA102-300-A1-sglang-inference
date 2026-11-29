# Experiment 13 (3090-M): agentic follow-up in chat shape, 2026-11-28

Instruments from the M4 repo: `scripts/bench/measure_extend_cost.py --multi-turn --prime-max-tokens 64` and
`scripts/eval/probe_multiturn_hit_determinism.py`, depths 8K / 24K / 48K labels, each preset AS SHIPPED via
`launch.sh` + `--enable-cache-report`, MAX_RUNNING=1, one preset at a time.
Inkling ran a local copy (`benchmarks/session-endurance/measure_extend_cost_inkling.py`): `--append-max-tokens 4`, since
Inkling samples its own message header, so the first visible token is the third. Its TTFT therefore includes ~2 decode
steps, and its prime used 1024 tokens.

| Preset | Hybrid cache (strategy / state slots) | First follow-up recompute (tokens) | Follow-up TTFT at ~9K / 26K / 50K | Hit determinism |
|---|---|:--:|:--:|:--:|
| `qwen38` | extra_buffer / 8 | 54–118 | 68–74 / 75–77 / 74–81 ms | PASS (noise-class) |
| `qwen36` | extra_buffer / 8 | ≤ 64-token suffix + tail | 65–67 / 65–69 / 67–72 ms | PASS (noise-class) |
| `gemma4-31b` | SWA only (no recurrent state) | small tail | 49–68 / 50–96 / 51–105 ms | PASS |
| `inkling2-mini` | extra_buffer / 433 (sconv) | 50–226 | 191–194 / 198–201 / 209–220 ms | **FAIL** at 8K and 24K (flip margin 0.76–1.58 nats > 0.7); 48K noise-class |

Readings:
- The M4 bug class (only the first prefill chunk tracks the grid state) is absent here. Every preset serves
  the chat-shape follow-up from an in-prompt checkpoint and recomputes tens of tokens, not a chunk.
- Inkling's TTFT is mostly eager extend: prefill CUDA graphs are off on the preset, and a 50–226-token extend runs
  through 48 layer passes. The small-extend prefill graph lever (shipped on `qwen38`) is the follow-up.
- Inkling's determinism FAIL is open. The discriminator is queued: `cache_hit_consistency` at chunk 4096 vs
  2048 + `cache_hit_crossarm`. If fresh-vs-fresh across chunk sizes diverges as much, it is rounding class;
  otherwise it is a restored-state defect.
- Step 4 (a side branch between turns evicting the primed checkpoints at `--max-mamba-cache-size 8`) was not
  exercised in this pass.

Receipts: `turn-tax-chat-<preset>-2026-11-28.json`, `multiturn-hit-determinism-<preset>-2026-11-28.json`.
