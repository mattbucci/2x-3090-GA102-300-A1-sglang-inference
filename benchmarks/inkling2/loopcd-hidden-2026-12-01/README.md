# inkling2-mini: LoopCD-Hidden and the other options of R9700 patch 153 on GA102 (2026-12-01)

Port of R9700 patch 153 onto our tree (`PORT-NOTES.md`; CPU unit test `scripts/eval/test_inkling2_loopcd_options.py`,
24 / 24): `SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden`, `_ADAPTIVE=0`, `_ALPHA`, per-request `loopcd_strength`, beside
our `_GATE=disagree`. In the serving tree, not yet exported to `patches/inkling2-main/`; inert without its switches.

Cost, one slot, DSpark, natural prompts, cold (`chain.log`, `*-bench.json`):

| arm | tok/s at 1K / 32K / 131K / 250K | cold TTFT at 250K | accepted tokens per cycle at 250K | pool |
|---|---|---|---|---|
| stock | 302.2 / 152.5 / 130.5 / 114.4 | 82.1 s | 2.36 | 546,858 |
| hidden 0.25 | 324.9 / 148.2 / 141.4 / 121.8 | 82.2 s | 2.50 | 546,858 |
| stock again | 301.9 / 152.6 / 130.4 / 114.4 | 82.0 s | 2.36 | 546,858 |

Hidden mode costs nothing: the stock pool and cold prefill, and a decode that differs only through the text it
writes (other tokens, other acceptance on one 256-token sample). The logit mode costs 10 % of the pool.

Rows with one right token (16,638, `scripts/eval/loopcd_teacher_probe.py`), served:

| top-1 right | MMLU | digits | copy | code | all |
|---|---|---|---|---|---|
| stock | 79.10 % | 70.9 % | 98.72 % | 90.83 % | 87.93 % |
| hidden 0.25 | 78.97 % | 69.6 % | 98.74 % | 90.85 % | 87.81 % (+61 / -80) |
| hidden 0.5 | 79.07 % | 70.1 % | 98.61 % | 90.92 % | 87.85 % (+177 / -189) |

No gain and no significant loss; unlike the plain logit guide it does not lose on code.

SWE-bench Lite, omp, the eight instances of LoopCD batch 4 (cells `inkling2-mini-omp-v5-lcd7-hid025` and
`-lcd7b-hid025`, a repeat): hidden 0.25 resolves 6/8 twice, the same six instances as LoopCD off, as the gated logit
guide at 1.0, and as reasoning effort 0.5. Five arms, one resolved set: these eight instances do not discriminate
(six the model always solves, two it never does), so a further arm on them reads nothing. A cell that can show a
difference has to be built from instances that flip between repeats of one arm.
