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

- Text-row guidance changes patches (6 of 10 in batch 1, 7 of 8 in batch 2 differ from the off arm) but not one
  outcome in 18 pairs at strength 0.5 or 8 pairs at 1.0. One empty patch with LoopCD off became a (failing) patch with
  it on.
- Session time moves by more between arms of one batch (+4 %, +18 %, -10 %) than LoopCD's decode cost explains: it is
  run-to-run variation of the sessions.
- The M4 rig's own sample read 5/26 off against 7/26 on, on its local scorer.

Batch 2's off arm was scored a second time: the first scoring crashed on a docker image deleted between the
harness's list and inspect calls.
Cells: `evals/swebench/runs/inkling2-mini-omp-v5-lcd{1,2}-*` (each with `arm-env.txt`).
