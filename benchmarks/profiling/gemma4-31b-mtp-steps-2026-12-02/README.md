# gemma4-31b MTP draft steps at depth, with the top-pages read on (2026-12-02)

`GEMMA_MTP_STEPS` (new preset knob, default 5 = the shipped 5 steps / 6 verified tokens). One boot per arm.

Single natural prompt per depth (`single-prompt-sweep.log`): cycle ms, accepted tokens a cycle, tok/s.

| steps | 1K | 32K | 131K | 258K |
|---|---|---|---|---|
| 5 | 20.6 ms, 3.43, 166 | 22.6 ms, 3.76, 166 | 27.1 ms, 3.14, 116 | 33.6 ms, 3.30, 98 |
| 5 again | 20.8, 3.43, 165 | 22.9, 3.76, 165 | 27.4, 3.14, 115 | 33.9, 3.30, 97 |
| 3 | 18.2, 2.95, 162 | 19.6, 2.91, 148 | 23.1, 2.81, 122 | 27.7, 3.00, 108 |
| 4 | 19.6, 3.32, 170 | 21.5, 3.48, 162 | 26.1, 3.24, 124 | 32.9, 3.27, 100 |
| 7 | 22.6, 4.12, 182 | 24.7, 3.94, 159 | 29.7, 3.32, 112 | 35.5, 3.52, 99 |

Eight questions on one cached passage per depth (`accept_probe.py`, `runs/acc-*-accept.json`, `chain.log`):

| steps | 131K tok/s median / mean | accepted a cycle | cycle ms | 250K tok/s median / mean | accepted a cycle | cycle ms |
|---|---|---|---|---|---|---|
| 5 | 118.0 / 130.4 | 3.46 | 27.2 | 106.3 / 108.9 | 3.62 | 33.6 |
| 5 again | 117.2 / 129.5 | 3.46 | 27.4 | 106.0 / 108.6 | 3.62 | 33.7 |
| 3 | 123.0 / 128.6 | 2.92 | 23.0 | 108.5 / 107.6 | 2.95 | 27.6 |
| 4 | 118.5 / 125.6 | 3.25 | 26.3 | 101.3 / 101.7 | 3.27 | 32.5 |

Verdict: NULL, 5 steps stay. Three steps shorten the cycle by 18 % at depth (two draft steps and two verify rows
fewer) and accept 18 % fewer tokens a cycle: 108 against 106-109 tok/s at 250K over eight questions, 129 against 130
at 131K. The single prompt's +10 % at 258K was that prompt's accepted path (3.30 a cycle at 5 steps there against
3.62 over the eight questions). Four steps are worse than either at 250K. A depth-dependent step count has nothing
to pick between.
