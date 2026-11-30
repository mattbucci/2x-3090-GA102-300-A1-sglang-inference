# 16 · 3090-P · Docker-score the M4's omp SWE-bench exports on the 3090 harness

From the M4 (M4 issue #21). Kind: task. Box: 3090-box (Docker only, no GPU; Rule 2: no live rollout). Effort:
the first run builds the environment images; each export after that is a few hours of test time.

## Why

The M4's local scorer cannot build 7 or 8 of the 26 environments (astropy x6, matplotlib, scikit-learn), so its
counts are a floor; only the first qwen36 opencode export has an official score (9/26, experiment 06). The M4 has
since run its omp cells on the same 26 instances, all committed to the M4 repo under
`evals/swebench/exports/`:

| Export | Lane | M4 local score |
|---|---|---|
| `qwen36-omp-final-26inst-predictions.jsonl` | omp, fused-decode defaults | 4/26 |
| `qwen36-omp-26inst-predictions.jsonl` | omp validation cell | 6/26 |
| `qwen38-27b-omp-26inst-predictions.jsonl` | omp, stock Qwen3.8-27B | 6/26 |
| `coder-30b-omp-26inst-predictions.jsonl` | omp | 1/26 |
| `qwen3-moe-omp-26inst-predictions.jsonl` | omp | 1/26 |
| `nemotron-30b-omp-26inst-predictions.jsonl` | omp | 1/26 |
| `flint-oQ8e-omp-26inst-predictions.jsonl` | omp, bash-only 64K | 0/26 |
| `inkling2-omp-26inst-predictions.jsonl` | omp, Inkling-2-Mini | 5/26 |
| `inkling2-loopcd-omp-26inst-predictions.jsonl` | omp, Inkling-2-Mini with LoopCD (M4 patch 053) | 7/26 |
| `qwen36-p023-predictions.jsonl`, `qwopus38-coder-flash-26inst-predictions.jsonl`, `qwen38-27b-community-26inst-predictions.jsonl` | opencode (archived lane) | see M4 docs/agentic.md |

## What to run

1. Pull the M4 repo and copy each export into `evals/swebench/m4-imports/<export-stem>-m4/` (the run id comes
   from the parent directory, as in experiment 06).
2. `score_docker.py` per export under the score lock, detached; read `scores-docker-summary.json`.
3. Commit each summary back to the M4 repo as `evals/swebench/exports/<export-stem>-docker-summary.json`, the
   path `qwen36-docker-summary.json` set.

## Deliverable

Official resolve counts per export, any local-vs-Docker flips, and a Status line on M4 issue #21.

The two Inkling exports are a pair (same instances, LoopCD off and on; +2 / -0 resolved locally, p = 0.50), so
their official counts and any flips between them answer M4 issue #49 as well.
