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

The draft is the default on these presets (`SPEC_DECODE=0` opts out); without the draft directory they serve plain.

## qwen36-ream, qwen38 and qwopus38

| preset | plain | MTP head, 3 steps | DSpark (`SPEC_DECODE=dspark`) |
|---|---|---|---|
| `qwen36-ream` (35B-A3B head on the merged-expert model) | 287.2 / 262.2 / 221.8 / 184.4 | **343.7 / 298.5 / 240.6 / 259.5** | |
| `qwen38` | 86.3 / 80.6 / 68.8 / 58.3 | **166.9 / 117.7 / 98.5 / 80.2** | 146.8 / 125.9 / 82.4 / 82.6 |
| `qwopus38` (the base model's head on the fine-tune) | 86.1 / 80.3 / 68.6 / 58.2 | **171.4 / 112.1 / 101.8 / 77.8** | |

- `qwen36-ream` at 250K rode a 3.35-token-a-cycle sample; at the 2.5 to 2.9 of its other points it would read about 200.
- `qwen38`: the head and DSpark trade points with the accepted path, but the head's cycle is cheaper at every depth
  (19.7 / 21.5 / 26.8 / 33.2 against 24.6 / 25.7 / 29.3 / 33.7 ms: it verifies 4 tokens, DSpark 9), its pool is 449K
  tokens against 321K, and it runs on the fp16 target. It replaces plain as the default; DSpark stays as an opt-in.
- Gate, plain / head in one session: `qwen38` caps 5/5 / 5/5, HumanEval 29 / 29, MMLU 54 / 54, needle 6/6, 256K
  reasoning 9/9; `qwopus38` 5/5 / 5/5, 30 / 30, 52 / 51, 6/6, 9/9; `qwen36-ream` 5/5 / 5/5, 30 / 30, 46 / 46, 6/6, and
  8/9 on the reasoning probe on both arms (the same multikey cell at 234K).

Google's assistants on the smaller Gemma 4 presets lose here: `../gemma-assistant-ab-2026-11-30/`.
