# Looped Qwen4 on LiveCodeBench v6 and SWE-bench Lite (issue #45)

The user's hypothesis: the looped model scores about the same as stock, but thinks less and makes fewer tool calls.
Stock Qwen4-35B-A3B was compared with looped T=3 (`QWEN4_LOOP=3`, adapter `ckpt_best.safetensors`). Neither arm
used a draft model. Both ran on the community INT4-RTN base through `patches/qwen4/003`. Setup and the first round
of probes are in `../looped-2026-12-05/`.

The card's vLLM command loads `ckpt_best_alesha_v3.safetensors` instead. It is the same adapter: every tensor
matches `ckpt_best` except that v3 renames keys, stores the 4×2048 parameters flat, and stores norm weights as
1 + w. The LoRAs in both files are all zero.

## LiveCodeBench v6, the card's 60 problems

| | stock T=1 | looped T=3 |
|---|---|---|
| passed | **34 / 60** | **28 / 60** |
| easy / medium / hard | 15/15 · 10/18 · 9/27 | 13/15 · 11/18 · 4/27 |
| reasoning tokens, mean / median | 11,240 / 3,884 | 11,204 / 4,061 |
| reasoning tokens, median on easy / medium / hard | 99 / 1,669 / 22,008 | 50 / 2,205 / 28,672 (cap) |
| answers that hit the 28,672-token cap | 17 | 17 |
| wall time, 4 requests at a time | 2,877 s | 4,187 s (1.46x) |

Paired by problem:
- solved by both: 24;
- solved only by stock: 10 (2 easy, 2 medium, 6 hard);
- solved only by looped: 4;
- exact McNemar p = 0.18.

Looped used fewer reasoning tokens than stock on 19 of 60 problems. The median paired difference is 0 and the mean
is −35 tokens. On the 24 problems both arms solved, looped's median was 278 reasoning tokens against stock's 179.

What this shows:
- **No reduction in thinking.** Means, medians and cap hits are the same on both arms.
- **Looped scored 6 points lower**, but the gap is inside the noise of one sampled pass over 60 problems (p = 0.18).

The card's own numbers on Qwen's FP8 base, from the same suite and sampling, were:
- stock: 29/60;
- the d=1 control: 24/60;
- T=3: 40/60;
- T=3 + LoopCD (ω 0.15): 39/60, with 14.5 % fewer tokens.

The card's d=1 control should behave like stock, yet it landed 5 problems below it. That puts the noise of one pass
over these 60 problems at about ±5. Our stock arm scored 5 above the card's stock; our looped arm scored 12 below
the card's T=3. Three things differ:
- our base has INT4 round-to-nearest experts, and the looped core reuses them three times;
- our serving stack is our SGLang port, not their vLLM build;
- we have no LoopCD arm. On the card, LoopCD is where the token reduction on this suite comes from; T=3 alone has
  no token figure for LiveCodeBench.

Files: `lcb-t1.json` and `lcb-t3.json` hold per-problem rows: pass, reasoning and completion tokens, finish reason
and wall time. The summary is in each file's `summary`. Driver: `scripts/eval/eval_livecodebench.py`, run with
`--workers 4` on a server with `--max-running 4`, `MAMBA_CACHE_SIZE=24` and decode graphs up to batch 4. Server
shape was the same on both arms.
