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
