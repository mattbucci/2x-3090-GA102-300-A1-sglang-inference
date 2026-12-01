# inkling2-mini: vendor DSpark recipe settings and DSpark-vs-plain greedy parity (2026-11-30)

One slot, fp8 KV, natural prompts, cold. `chain.log` has every arm; `*-bench.json` the depth sweeps.

| arm | tok/s at 1K / 32K / 131K / 250K | tokens per cycle at 250K | pool |
|---|---|---|---|
| shipped DSpark | 302.6 / 153.1 / 131.4 / 115.1 | 2.36 | 546,858 |
| `--speculative-num-draft-tokens 8` | 301.8 / 152.7 / 130.7 / 114.8 | 2.36 | 546,858 |
| `SGLANG_OPT_DSV41_DSPARK_MID_FOLD`, `_PREPARE_INPUTS_ONCE`, `_SKIP_PREFILLED_INPUTS` = 1 | 301.1 / 152.2 / 130.5 / 114.5 | 2.36 | 546,858 |
| `--page-size 128` | 300.7 / 152.2 / 130.6 / 115.1 | 2.36 | 546,816 |
| plain | 117.0 / 111.4 / 97.5 / 84.5 | | 678,467 |

- The three recipe settings are nulls here: same cycles, same accepted tokens, greedy outputs identical to the shipped
  arm on 24 of 24 prompts for the draft-token and switch arms (16 of 24 for page size 128).
- Greedy parity, 24 HumanEval prompts, 200 tokens: every arm repeats itself exactly after a cache flush (24 / 24),
  and DSpark equals plain on 1 of 24. The two streams share a prefix (median about 190 characters) and part at a
  low-margin row inside the thinking text; neither is malformed. This is the path sensitivity of issue #36 (a verify
  row and a decode row of one position differ at uncertain rows), not sampled acceptance at temperature 0.
