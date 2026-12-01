# inkling2-mini: reasoning effort on SWE-bench Lite (omp lane, 8 instances, 2026-11-30)

`SGLANG_INKLING_DEFAULT_REASONING_EFFORT` on the server (omp sends no effort); batch 4's ids, its LoopCD-off arm as
the default-effort reference. Cells `evals/swebench/runs/inkling2-mini-omp-v5-{lcd4-off,eff05,eff02}`.

| effort | resolved | rollout time, total | thinking characters written | other characters |
|---|---|---|---|---|
| 0.9 (default) | 6/8 | 3,667 s | 408,707 | 130,725 |
| 0.5 | 6/8 (same six) | 3,596 s | 126,515 | 67,360 |
| 0.2 | 5/8 (sympy-22840 lost, 56 s session) | 2,508 s | 109,495 | 58,473 |

- Effort 0.5 writes a third of the thinking text and resolves the same six instances; rollout time does not fall
  with it at this size (the per-instance times move both ways).
- Effort 0.2 ends two sessions within two minutes and loses one resolved instance.
- Eight instances: one flip is not a result. Effort is a live lever worth a larger paired cell; nothing ships on this.

## 24 further instances, effort 0.9 against 0.5 (2026-12-01)

Cells `inkling2-mini-omp-v5-eff6-{09,05}`; ids in each cell's `predictions.jsonl`.

| effort | resolved | rollout time, median / total without sphinx-8801 | thinking characters written |
|---|---|---|---|
| 0.9 (default) | 15/24 | 441 s / 12,319 s | 1,394,451 |
| 0.5 | 14/24 | 426 s / 11,270 s | 386,559 |

- 14 instances resolve in both arms, one only at 0.9, none only at 0.5 (exact p = 1.0). With the first 8: 21/32
  against 20/32, one discordant pair.
- Effort 0.5 writes 28 % of the thinking text for 9 % less rollout time: session time is tool calls and image
  builds more than thinking.
- sphinx-8801 is left out of the times: its image build hung on a package mirror for an hour in the 0.5 arm.
- The 0.5 arm was scored a second time; the first scoring ran with the root disk full.
- Not adopted: the time saved is small and one flip in 32 pairs does not show that it is free.
