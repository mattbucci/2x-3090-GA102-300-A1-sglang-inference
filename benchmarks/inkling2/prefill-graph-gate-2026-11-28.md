# Inkling-2-Mini prefill CUDA graph (patch 003): gate, 2026-11-28

Arms on one tree (001 + 002 + 003), same boot recipe, prefill graph on (`full`, buckets 1..256, one request) vs off.

| Check | Graph | Eager | Reference |
|---|---|---|---|
| Greedy chat (`chat3.py`) | byte-identical to the 11-22 eager boot | — | 11-22 boot |
| MMLU-57, 1024-token budget | 53/57 | 50/57 | 53/57 (11-22, 4096 budget) |
| HumanEval-30, 1024-token budget | 25/30 | 23/30 | 29/30 (11-22, 4096 budget) |
| Needle 16K + 131K × 0.1 / 0.5 / 0.9 | 6/6 | 6/6 | — |
| HumanEval-30, 4096-token budget (per problem) | **29/30** | — | 29/30 (11-22, same budget) |
| MMLU-200 default instrument | 150/171 | — | 147/171 (`inkling2-mini.json`, 11-22) |
| Follow-up first token, +1 token at 10.5K / 31.5K / 63K | 84 / 94 / 116 ms | 194 / 198 / 209 ms | — |

- The HumanEval gap to 29/30 is the instrument, not the graph. `eval_and_chart --run` answers within 1024 tokens
  (`--mc-budget 0` = auto 1024); the 11-22 receipt passed 4096. Seven 11-22 answers ran past 1024 tokens
  (HumanEval/2, 10, 11, 17, 21, 22, 25), five of them passing, which accounts for 29 → 25. The eager arm on
  the same budget scores 23/30. The graph arm is at or above eager on every row.
- At the 11-22 budget (4096, per-problem receipt) the graph build scores 29/30 again. HumanEval/1 now runs out
  of tokens and HumanEval/11 now passes. No answer is byte-identical to 11-22: each matches its opening
  reasoning for 20–40 tokens, then words it differently. This is the alignment sensitivity of experiment 13b
  (changing only the prefill chunk size diverges as early), here from today's prefill attention summing in a
  different order than the 11-22 kernel.
- Graph replay covers every extend of ≤ 256 tokens: short prompts entirely, the follow-up tail of a cached
  conversation, and the last chunk of a long prompt. Longer chunks stay eager.
- Receipts: `benchmarks/quality/inkling2-mini-ab-{graph,eager}-2026-11-28.json`,
  `humaneval30-4096-inkling2-mini-prefillgraph-2026-11-28.json` (per problem, with outputs),
  `inkling2-mini-prefillgraph-2026-11-28.json` (default instrument, stopped before LAB-Bench),
  `benchmarks/session-endurance/turn-tax-chat-inkling2-mini-prefillgraph-2026-11-28.json`.
