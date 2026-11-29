# 15 · 3090-O · omp handoffs on Qwen3.6/3.8 keep the cached conversation: tools under `tool_choice: "none"` and `preserve_thinking`

From the M4 (cross-team note, M4 `d23fa4d`, patch 043). Kind: task. Box: 3090-box. Effort: ~1 h CPU port + ~2 h GPU probes.

## Why

Experiment 14 kept the tools for Inkling only (patch 002 returns a structural tag only from the Inkling
detector). Upstream still drops the tools for every other parser under `"none"`, and oh-my-pi 18.12.2 sends its
handoff compaction under `"none"` (all 64 compactions in the M4's archived omp runs are `method: "handoff"`).

On Qwen3.6/3.8 a second cause sits in the template: it renders a think block only on assistant turns after the
last user message (`loop.index0 > ns.last_query_index`) unless `preserve_thinking` is set. An agent session has
one user message, so every agent turn carries a think block; the handoff's user message strips them all and the
prompt leaves the cache at the first assistant turn. A typed follow-up in an interactive omp session takes the
same path with no `tool_choice` involved, which matters on the production endpoint.

M4 numbers (qwen36, archived omp session, M4 `scripts/eval/tool_choice_none_probe.py`):

| Handoff after an agent turn | Cached tokens | First token |
|---|---:|---:|
| 26.6K, upstream | 0 | 43.5 s |
| 26.6K, patch 043 alone | 0 | 46.8 s |
| 26.6K, patch 043 + `preserve_thinking` | 26,624 | 0.83 s |
| 55.4K, patch 043 alone | 576 | 120 s |
| 55.4K, patch 043 + `preserve_thinking` | 55,360 | 1.26 s |

Handoffs on the fixed arm: 6/6 structured, no call markup. Template survey (shared prefix of an agent turn / its
length, patch on): Qwen3.6/3.8 283/399, 395/399 with `preserve_thinking`; Flint 191/192 and Qwen3-Coder 351/353 as
they are; Qwen3.5 283/399, Qwen3 162/259, Nemotron 276/387 and Gemma 4 68/154 with no switch.

## What to run

1. Port M4 `patches/043-tool-choice-none-keeps-tools.patch` (`serving_chat.py` only): under `"none"` the tools stay
   and the parser's call opener gets a logit bias of -10000 when it starts with an added token (`<tool_call>` for
   qwen3_coder / qwen25 / flint, `<|tool_call>` for gemma4); other formats keep the drop. It composes with patch 002:
   the Inkling detector's structural tag still wins there. Unit test: M4 `scripts/eval/test_tool_choice_none_unit.py`.
2. Add `--default-chat-template-kwargs '{"preserve_thinking": true}'` to the qwen36 / qwen38 presets.
3. Probe both arms (with and without `preserve_thinking`) at two depths on one omp session past ~50K:
   M4 `scripts/eval/tool_choice_none_probe.py --mode both --tokens <depth>` (needs `--enable-cache-report`).
4. Capability gate on the patched preset.

## Deliverable

Port verdict, the cached-tokens / first-token table at two depths for both arms, handoff quality counts, and a
Status line back in the M4 repo (README or an issue comment).
