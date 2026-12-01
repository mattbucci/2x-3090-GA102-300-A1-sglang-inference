# inkling2-mini: NaN probe on DSpark verify rows (2026-11-30)

The prefill guard (patch 006) does not see speculative verify rows; upstream SGLang added a probe on every verify
after our base. This is our own probe in `dspark_worker_v2.py`: it logs a verify whose rows hold NaN.
`chains.log` holds the three rounds (probe on with one injected NaN, probe off), one slot, natural prompts, cold.

| probe | tok/s at 1K / 32K / 131K / 250K |
|---|---|
| off | 300.4 / 152.0 / 130.3 / 114.4 |
| read right after the verify forward (rounds 1 and 2) | 265.2 / 136.2 / 117.9 / 105.1 |
| computed after the verify, read at the top of the next step (round 3) | 290.2 / 147.6 / 127.2 / 112.4 |

- The injected NaN is logged on both ranks in every round; greedy outputs are unchanged (24 / 24).
- Reading the flag where it is computed waits for the verify forward: 9-12 % of decode. Read at the top of the next
  step it still costs 2-3 %, so the probe is opt-in (`SGLANG_RDNA4_VERIFY_NAN_PROBE=1`), a diagnostic and not a
  default. No verify NaN has been logged on this rig.
