# Inkling-2-Mini: the same prefix gives a different next-token row by path, at uncertain rows only (issue #36, 2026-11-30)

Found through R9700's LoopCD gate, whose decode-rows check fails on this rig (and on its own stock control).

What was measured, stock server (LoopCD off), plain:

| comparison (same token ids) | result |
|---|---|
| cold prefill twice (cache flushed) | identical, all 20 rows (`threeway.json`) |
| cache-hit request twice | identical (`hit-*.json`, max 0.0) |
| cold prefill vs the cache-hit request (the tail after the last 64-token conv snapshot recomputed) | rows whose best token holds about 1.0: within 0.007 TV; rows whose best token holds 0.3 to 0.9: 0.07 to 0.84 TV, best token changed in several |
| the same, prefill graphs disabled | same rows, same size (`hit-nograph.json`) |
| the same, bf16 KV | same prompts, other rows (`hit-bf16kv.json`): the cold rows themselves differ between fp8 and bf16 KV at those positions |
| decode row vs prefill row, thinking rows, six builds incl. the 11-28 tree | 0.031 to 0.039 mean TV on every build (R9700: 0.026 to 0.040) |
| decode row vs prefill row, continuation text rows | 0.027 to 0.035 mean TV here, about 0.013 to 0.016 on R9700 |

Reading: every path is deterministic, and the paths agree wherever the model is sure. Where it is unsure (digits
in tool results: disk sizes, test counts) any numeric difference between two paths -- cold against extend, decode
against prefill, fp8 against bf16 KV -- moves the row by tenths of TV, about as much for a 0.2 % kernel difference as
for the 6 % of fp8 KV. That is the signature of a response that is not smooth at those rows, not of one broken
path; the checkpoint's 4-bit expert activations are the likely source (a rounding boundary crossed). It is not the
cache path (cold = cold, hit = hit), not prefill graphs, not fp8 KV, and not this weekend's kernels.

Consequences: R9700's decode-rows thresholds (guide fraction 0.9 to 1.1, 80 % of changed best tokens) measure this
rig's path noise as much as the guide (0.86 to 0.91 and 68 to 71 % here; the stock control 74 to 87 %). LoopCD's own
checks (strength 0 = off, reference visits = a one-pass model, guided prefill rows = the formula) pass. Instruments:
`dvp.py` (decode vs prefill over a probe streams receipt), `threeway.py`, `hitrepro.py`.
