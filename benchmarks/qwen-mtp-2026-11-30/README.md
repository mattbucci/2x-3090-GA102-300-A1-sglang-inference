# Qwen3.6 MTP heads as drafts on 2x3090 (2026-11-30)

The original Qwen3.6 checkpoints carry a multi-token-prediction head (`mtp.*`, 15 tensors / 425M parameters on the
27B, 19 / 845M on the 35B-A3B) that our AWQ conversions dropped; the M4 rig found it drafts well on MLX. SGLang
v0.5.23 loads it as an EAGLE-style draft (`models/qwen3_5_mtp.py`): one full-attention block, the target's embedding
and LM head shared, a one-layer KV pool of its own. `scripts/specforge/extract_qwen_mtp.py` writes the draft
directory from the original repo or a local base.

Cold natural-text decode, 256-token outputs, every cycle logged (`ab.log`); tok/s at 1K / 32K / 131K / 250K actual:

| preset | plain | 3 draft steps | 2 | 1 |
|---|---|---|---|---|
| `qwen36-dense` (27B dense) | 86.1 / 80.4 / 68.8 / 58.3 | **156.9 / 144.0 / 101.0 / 84.8** | 146.3 / 133.4 / 96.0 / 81.5 | 122.0 / 113.8 / 94.1 / 85.2 |
| `qwen36` (35B-A3B MoE) | 286.4 / 260.8 / 220.2 / 183.5 | **362.4 / 288.0 / 253.7 / 210.4** | 349.3 / 287.8 / 256.4 / 205.0 | 296.3 / 261.1 / 254.3 / 211.3 |

- `qwen36-dense`: 1.82x / 1.79x / 1.47x / 1.45x; 3.1 tokens a cycle at 1K and 2.8 at 250K; pool 449K tokens (661K
  plain); cold TTFT 8.5 / 53.4 / 153.4 s against 8.1 / 50.9 / 145.6 s.
- `qwen36`: 1.27x / 1.10x / 1.15x / 1.15x; pool 1.26M (1.76M plain); cold TTFT 2.4 / 18.5 / 56.9 s against 2.3 / 16.8 /
  52.4 s. On MLX this model lost on prose; here the verify is cheap enough to win at every depth.
- All arms booted first try on the INT4 targets with graphs captured.

Gate, plain and draft in one session (`gate.log`):

| | `qwen36-dense` plain / draft | `qwen36` plain / draft |
|---|---|---|
| capabilities (thinking, tools, vision, video) | 5/5 / 5/5 | 5/5 / 5/5 |
| HumanEval-30 | 30 / 30 | 30 / 30 |
| MMLU-57 | 55 / 55 | 50 / 53 |
| natural needle, 131K + 229K x 3 depths, checkpoint sampling defaults (draft arm) | 6/6 | 6/6 |
| 256K reasoning probe (draft arm) | 9/9 | 9/9 |

The draft is the default on both presets (`SPEC_DECODE=0` opts out); without the draft directory they serve plain.
