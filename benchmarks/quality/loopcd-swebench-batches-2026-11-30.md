# LoopCD on SWE-bench Lite, a few instances at a time (inkling2-mini, omp lane, 2026-11-30)

Bare-served `inkling2-mini` as shipped (fp8 KV, DSpark), LoopCD from the port of R9700 patches 149 / 150 (not yet in
`patches/inkling2-main/`). One-off cycles through `run_model_cycle.sh`; every arm passed the prediction and leak
audits and is scored with the docker harness. Ids are from the M4 rig's 26-instance LoopCD sample.

| batch | instances | arm | resolved | discordant vs off | rollout time, median / total |
|---|---|---|---|---|---|
| 1 | first 10 in dataset order (astropy x6, django x4) | off | 6/10 | | 303 s / 3,166 s |
| 1 | | LoopCD, strength 0.5 | 6/10 | 0 | 316 s / 3,300 s |
| 2 | django-11039, matplotlib-18869, seaborn-2848, flask-4045, requests-1963, requests-2148, xarray-3364, pylint-5859 | off | 2/8 | | 294 s / 3,630 s |
| 2 | | LoopCD, strength 0.5 | 2/8 | 0 | 468 s / 4,279 s |
| 2 | | LoopCD, strength 1.0 | 2/8 | 0 | 304 s / 3,258 s |
| 3 | pylint-6506, pytest-11143, pytest-11148, scikit-learn-10297, sphinx-10325, sphinx-10451, sympy-11400, sympy-11870 | off | 3/8 | | 336 s / 3,891 s |
| 3 | | LoopCD 0.5, thinking rows guided too | 3/8 | 0 | 294 s / 2,964 s |
| 3 | | LoopCD 1.0, thinking rows guided too | 4/8 | 1 (sympy-11400 resolved) | 297 s / 2,529 s |
| 4 | django-12184, django-13964, django-15851, matplotlib-25332, pytest-8365, sphinx-8627, sympy-16281, sympy-22840 | off | 6/8 | | 345 s / 3,667 s |
| 4 | | LoopCD 1.0, all rows, only where the passes disagree | 6/8 | 0 | 266 s / 3,917 s |

- Text-row guidance changes patches (6 of 10 in batch 1, 7 of 8 in batch 2 differ from the off arm) but not one
  outcome in 18 pairs at strength 0.5 or 8 pairs at 1.0. One empty patch with LoopCD off became a (failing) patch with
  it on.
- Session time moves by more between arms of one batch (+4 %, +18 %, -10 %) than LoopCD's decode cost explains: it is
  run-to-run variation of the sessions.
- Guiding thinking rows as well (batch 3, what the paper does: it guides every token) gives 3/8 at strength 0.5
  with no discordant instance, and 4/8 at 1.0: one instance gained (sympy-11400) and one unresolved patch became an
  empty one (sympy-11870, the session ended without an edit). One flip in 8 pairs is not a result (exact p = 1.0).
- Sample size: no flip in 18 pairs bounds the discordant share below about 15 %. An effect of the size the paper
  reports for capable models (0 to 3 points) needs on the order of a thousand pairs, so these batches can catch a
  breakage or a large effect and cannot tune strength on resolve rate.
- The M4 rig's own sample read 5/26 off against 7/26 on, on its local scorer.

Batch 2's off arm was scored a second time: the first scoring crashed on a docker image deleted between the
harness's list and inspect calls.
Cells: `evals/swebench/runs/inkling2-mini-omp-v5-lcd{1,2,3}-*` (each with `arm-env.txt`).

## First pass against final pass, teacher-forced (no new GPU time)

`scripts/eval/loopcd_onepass_gap.py` over the port gate's receipts: 1,799 prefill-sampled rows of six written
conversations (1,286 text rows, 513 thinking rows), top-40 from the stock server and from the one-pass server, the
document's own next token as reference. Summary: `benchmarks/inkling2/loopcd-2026-11-30/onepass-gap-teacher-forced.json`.

| rows | first pass top-1 differs from final | reference token is top-1: final | first pass | guide 0.25 | guide 0.5 | guide 1.0 |
|---|---|---|---|---|---|---|
| all 1,799 | 35.2 % | 70.5 % | 57.9 % | 70.2 % | 68.9 % | 67.9 % |
| text 1,286 | 32.0 % | 74.3 % | 62.3 % | 74.3 % | 72.9 % | 72.0 % |
| thinking 513 | 43.1 % | 61.0 % | 47.0 % | 59.8 % | 58.7 % | 57.5 % |

- The first pass is a real "weak" branch on this model: it disagrees with the final pass on a third of rows and on
  61-77 % of rows where the final margin is under 0.5, the range the paper reports for its models.
- Extrapolating past the final pass does not move toward the written text: at strength 0.5 the guide changes the top
  token on 9.2 % of rows, 29 toward the reference token and 58 away from it; at 1.0, 40 toward and 87 away. Rows with a
  final margin of 0.9 or more never change.
- The simulated guide matches the served guided arm's top token on 98.2 % of text rows; the served arm itself reads
  72.9 % against 74.3 %.
- Limits: the reference is one written continuation, and a low-margin row often has several valid next tokens, so a
  flip away from it is not always an error. The follow-up uses rows with one right token (answer letters, digits,
  verbatim copies).

## Rows with one right token (16,638 rows, stock server and one-pass server)

`scripts/eval/loopcd_teacher_probe.py`: 6,000 MMLU answer letters without reasoning, 1,000 digits of sums and
products, 5,320 tokens of file lines repeated verbatim, 4,318 tokens of HumanEval canonical solutions. Guides are
simulated from the two receipts; full table `benchmarks/inkling2/loopcd-2026-11-30/teacher-forced-sweep.txt`.

| top-1 on the right token | MMLU | digits | copy | code | all |
|---|---|---|---|---|---|
| final pass | 79.10 % | 70.9 % | 98.72 % | 90.83 % | 87.93 % |
| first pass | 10.83 % | 2.0 % | 81.64 % | 86.27 % | 52.52 % |
| guide, adaptive 0.5 | 79.30 % (+66 / -54) | 71.0 % (+1 / -0) | 98.74 % (+5 / -4) | 90.18 % (+12 / -40, p 0.0001) | 87.84 % |
| guide, adaptive 1.0 | 79.25 % (+94 / -85) | 71.4 % (+5 / -0) | 98.72 % (+6 / -6) | 89.90 % (+19 / -59) | 87.77 % |
| adaptive 1.0, only rows where the passes disagree | 79.43 % (+78 / -58, p 0.10) | 71.2 % (+3 / -0) | 98.68 % (+1 / -3) | 90.69 % (+2 / -8) | 88.02 % |

- On answer rows the first pass is not a weak model but an uninformed one (11 % on four-way questions, below
  chance on the letter because it rarely proposes a letter at all); the guide's gain there is a fraction of a point
  and not significant at 6,000 questions.
- On code the plain guide is a significant loss: it moves the top token off the canonical one three times as often
  as onto it. Restricting the guide to rows where the two passes disagree removes that loss and keeps the MMLU and
  digit gains, so it is the only variant that is never worse than the stock model.
- A plausibility mask (0.1) changes no top token at any strength; it only matters under sampling.
- Verbatim copies are unaffected (98.7 % either way), so the failed-edit counts in the SWE-bench cells (1 of 40 edit
  calls with LoopCD off, 23 of 70 with text rows guided, 1 of 22 with thinking guided too) are not explained by the
  top token of copy rows.
- The gate is served as `SGLANG_RDNA4_INKLING_LOOPCD_GATE=disagree`.

## The disagreement gate, served (batch 4 and the 16,638 rows)

- Served at strength 1.0 on the single-right-token rows, the gate's top token equals the simulation's on 99.15 % of
  rows and it is right on 87.92 % against the stock server's 87.93 % (MMLU 79.40 vs 79.10, digits 69.7 vs 70.9, copy
  98.74 vs 98.72, code 90.64 vs 90.83): neutral. Digits match the simulation on 95 % of rows only, which was not
  re-checked against a second stock boot.
- SWE-bench batch 4, all rows guided: the same six instances resolve in both arms. One unresolved patch became an
  empty one (sympy-16281); with sympy-11870 in batch 3 that is 2 empty patches in 16 sessions with thinking guided
  at strength 1.0 against 0 in 42 sessions with LoopCD off.
- Over the four batches: 42 arm-against-off pairs, one outcome flip.

## Same-arm noise floor: LoopCD off twice on 58 instances (2026-12-01)

Cell `inkling2-mini-omp-v5-off-rep2` re-rolls every instance already rolled once with LoopCD off at the default
effort (batches 1-4 and the 24-instance effort reference); flips in
`benchmarks/quality/inkling2-swebench-off-repeat-flips-2026-12-01.json`.

| | resolved | both | only this run | neither |
|---|---|---|---|---|
| first run | 32/58 | 31 | 1 (xarray-4248) | 24 |
| second run | 33/58 | 31 | 2 (astropy-14365, django-11964) | |

- Two identical sampled runs disagree on 3 of 58 instances (5 %). Every arm-against-off comparison so far (LoopCD
  text / thinking / gated / hidden, effort 0.5 and 0.2: 75 pairs, 3 discordant) sits inside that.
- 55 of 58 outcomes are fixed for this model on this lane, so a cell of flip-prone instances cannot be assembled
  from a sample this size (three instances); a decoding lever of a few points needs the full 300 more than once.
