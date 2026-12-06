# Looped Qwen4 on LiveCodeBench v6 and SWE-bench Lite (issue #45)

The user's hypothesis: the looped model scores about the same as stock, but thinks less and makes fewer tool calls.
Stock Qwen4-35B-A3B was compared with looped T=3 (`QWEN4_LOOP=3`, adapter `ckpt_best.safetensors`). Neither arm
used a draft model. Both ran on the community INT4-RTN base through `patches/qwen4/003`. Setup and the first round
of probes are in `../looped-2026-12-05/`.

The card's vLLM command loads `ckpt_best_alesha_v3.safetensors` instead. It is the same adapter: every tensor
matches `ckpt_best` except that v3 renames keys, stores the 4×2048 parameters flat, and stores norm weights as
1 + w. The LoRAs in both files are all zero.

## LiveCodeBench v6, the card's 60 problems

| | stock T=1 | looped T=3 | T=3 + LoopCD (ω 0.15) |
|---|---|---|---|
| passed | **34 / 60** | **28 / 60** | **36 / 60** |
| easy / medium / hard | 15/15 · 10/18 · 9/27 | 13/15 · 11/18 · 4/27 | 15/15 · 11/18 · 10/27 |
| reasoning tokens, mean / median | 11,240 / 3,884 | 11,204 / 4,061 | 11,611 / 5,979 |
| reasoning tokens, median on easy / medium / hard | 99 / 1,669 / 22,008 | 50 / 2,205 / 28,672 (cap) | 70 / 2,611 / 20,275 |
| completion tokens, mean | 11,611 | 11,579 (−0.3 %) | 12,017 (+3.5 %) |
| answers that hit the 28,672-token cap | 17 | 17 | 16 |
| wall time, 4 requests at a time | 2,877 s | 4,187 s (1.46x) | 4,307 s (1.50x) |

Paired by problem (exact McNemar on the discordant pairs, Wilcoxon on the per-problem reasoning difference):

| | only the first solved | only the second solved | McNemar p | reasoning, total | Wilcoxon p |
|---|---|---|---|---|---|
| stock vs T=3 | 10 (2 easy, 2 medium, 6 hard) | 4 | 0.18 | −0.3 % | 0.77 |
| stock vs T=3 + LoopCD | 3 | 5 | 0.73 | +3.3 % | 0.19 |
| T=3 vs T=3 + LoopCD | 5 | 13 | 0.10 | +3.6 % | 0.29 |

On the problems both arms solved, the looped arm thought more, not less: +12 % against stock for T=3 (24
problems) and +14.5 % for T=3 + LoopCD (31 problems).

What this shows:
- **No reduction in thinking on any looped arm.** Means, cap hits and completion tokens are within a few percent of
  stock; medians go up.
- **Scores are within noise of stock.** T=3 + LoopCD scored 36 to stock's 34 (p = 0.73). Plain T=3 scored 28
  (p = 0.18). LoopCD's +8 over plain T=3 is the largest gap here and is still p = 0.10.

The card's numbers on Qwen's FP8 base, same suite and sampling (`SCORECARD_QWEN4_35B.md` in the reference repo
for the token columns):

| | stock | d=1 control | T=3 | T=3 + LoopCD |
|---|---|---|---|---|
| passed | 29 / 60 | 24 / 60 | 40 / 60 | 39 / 60 |
| tokens vs stock | 13,378 | | 12,670 (−5.3 %) | −14.5 % |

The card's d=1 control is the same function as stock (all LoRA B zero), yet it landed 5 problems below it, so one
sampled pass over these 60 problems moves by about ±5. Our stock arm is 5 above the card's; our T=3 is 12 below the
card's and our T=3 + LoopCD 3 below. The card's token savings did not reproduce: −0.3 % against its −5.3 % for
T=3, +3.5 % against its −14.5 % for T=3 + LoopCD. What differs from the card:
- our base has INT4 round-to-nearest experts, and the looped core reuses them three times;
- our serving stack is our SGLang port (`patches/qwen4/003`, `005`), not their vLLM build. LoopCD-Hidden matches
  the reference `loop_guards.py` exactly in a unit test (`patches/qwen4/tests/test_loopcd_hidden.py`), and the boot
  log confirms the card's settings (`omega 0.150, ref first, per-stream RMS match`).

Files: `lcb-t1.json`, `lcb-t3.json` and `lcb-t3cd.json` hold per-problem rows: pass, reasoning and completion
tokens, finish reason, wall time, and the last 8,000 characters of the answer (`lcb-t3cd.json` only). The summary is
in each file's `summary`. Driver: `scripts/eval/eval_livecodebench.py`, run with `--workers 4` on a server with
`--max-running 4`, `MAMBA_CACHE_SIZE=24` and decode graphs up to batch 4; the LoopCD arm adds
`SGLANG_QWEN4_LOOP_CD_OMEGA=0.15`. Server shape was the same on all three arms.

## SWE-bench Lite, omp, paired by instance

Stock against looped T=3, both without a draft model (`SPEC_DECODE=0`), 12 instances a batch, one rollout each.
LoopCD is off here: the card applies it only to the thinking suites.

| batch 2 (12 pairs) | stock | T=3 | paired |
|---|---|---|---|
| resolved | 5 | 5 | the same 5 instances |
| tool calls, total / median | 759 / 58 | 729 / 60 | 5 of 12 fewer; Wilcoxon p 0.99 |
| turns, total | 693 | 687 | p 0.92 |
| reasoning tokens, total / median | 619,803 / 30,538 | 738,056 / 47,099 | 5 of 12 less; p 0.57 |
| rollout seconds, total / median | 11,020 / 728 | 16,432 / 1,310 | |

Both leak audits are clean: 0 exposed, and the isolation proof (network none, refs stripped, clean mounts, git
re-initialised) holds on 12 of 12. T=3 had one empty patch (xarray-3364, at the wall). The slower arm reaches the
wall-clock cap more often, 4 rollouts near 2,100 s against 2, which can only shorten its sessions; it still used
more reasoning.

File: `swe-b2-shape.json` (`evals/swebench/session_shape.py` over the two run directories).
