# 14 · 3090-N · Inkling 2: keep tools under `tool_choice: "none"` (R9700 patch 140); fan-out settings

From the R9700 (R9700 commits `8390c32`, `70137db`, `5b84fb8`, `21ad9b5`). Kind: task. Box: 3090-box.
Effort: ~1 h CPU port + replay, ~2 h GPU probes; the fan-out part is optional.

## Why

oh-my-pi compacts a long session with a handoff prompt sent as `tool_choice: "none"` (`max_completion_tokens`
32000). Upstream `serving_chat.py` passes the tools to the template only `if effective_tools and
request.tool_choice != "none"`, and turns tool parsing off. Two costs on Inkling-2-Mini:

- The compaction prompt no longer matches the cached conversation: at 158K, 0 cached tokens and 77 s to the
  first token on the R9700.
- Inkling, reading a history full of tool calls with no tools declared, calls one anyway, and the raw
  `<|message_model|>bash<|content_invoke_tool_json|>{...}` comes back as the summary. In a fan-out run the
  orchestrator lost its spec after compaction, invented an instruction and deleted a working implementation
  (17 of 24 hidden checks; the same prompt otherwise passes 24 of 24).

R9700 patch 140 keeps the tools in the prompt and samples under an xgrammar structural tag: after every
`<|message_model|>` header the next token must be `<|content_thinking|>` or `<|content_text|>`, and the
message body excludes the two invoke tokens. A logit ban alone is not enough (8 of 8 empty answers: Inkling
writes the tool name after the header). Generic hook: `BaseFormatDetector.tool_choice_none_structural_tag()`
returns `None`; only the Inkling detector returns a tag.

| oh-my-pi handoff probe on a real session, 8 samples per arm | Upstream | Patch 140 |
|---|:---:|:---:|
| Structured handoffs at 94K | 7 (1 raw-markup leak) | 7 (1 loop to the 32K limit) |
| Structured handoffs at 158K | 6 (2 leaks) | 8 |
| 158K compaction: cached tokens, time to first token | 0, 77.2 s | 155,648, 2.3 s |

Known remaining case: a request only a tool can answer, sent under `none`, now loops to the length limit
instead of leaking markup. Receipt: R9700 `benchmarks/inkling2/tool-choice-none-handoff-ab.json`.

## What to run

1. Check that your tree still has the gate: `grep -n 'tool_choice != "none"'
   python/sglang/srt/entrypoints/openai/serving_chat.py` in `/data/sglang-main-inkling` (upstream main, not
   v0.5.23, so the patch may need a re-anchor).
2. Port R9700 `patches/140-inkling2-tool-choice-none-keeps-tools.patch` (4 files: `base_format_detector.py`,
   `inkling_detector.py`, `serving_chat.py`, and the unit test
   `test_tool_choice_none_keeps_inkling_tools_under_a_no_call_grammar`). Strict apply, then the unit test.
3. Probe both arms on one server each, same session file, 8 samples:
   `scripts/eval/tool_choice_none_handoff_probe.py <port> <omp session.jsonl> scripts/eval/omp_handoff_prompt.txt
   <K turns> 8 <out.jsonl>` (R9700 repo). Count `structured` / `markup` / `loop` and read the request's
   cached tokens. Any oh-my-pi session past ~90K works as the input.
4. Run your capability probe on the patched server (tool call, thinking, image).

## Fan-out settings (optional; the R9700 numbers are for its 437K-token full pool)

Your preset runs Inkling at `MAX_RUNNING=1`, which queues every subagent. On the R9700 the agent-team settings
that held across 12 runs of a five-part feature on one Go repo (`evals/fanout`, `--task shared`):

| Setting | R9700 value | Evidence |
|---|---|---|
| Slots | 32, decode graphs to 32 | 24 of 24 modules in 9 to 18 min; 1-slot presets hit the 30 min wall |
| Window pool | `--swa-full-tokens-ratio 0.25 --strip-thinking-cache` | sessions past ~10 lost their cache at 0.1 |
| Prompt | `orchestrate` + spec fastest (14 to 25 min, 6M to 10M tokens); `workflowz` + spec + a written plan to fix the split (27 to 39 min, 14M to 26M) | all 24/24 |
| `task.maxConcurrency` | at least the plan's largest phase | 6 and 24 measured the same; 3 made the orchestrator merge the plan |
| Agents | up to 12 on one codebase; up to 24 only for small independent tasks | agents at once x context each under ~400K: 24 x 60K filled the pool, 0 of 24 finished |

Agent count did not change correctness (24/24 at 0 to 12 subagents); 12 agents wrote twice the tests, and a
mutation score of those tests (`evals/fanout/mutation_score.py`) overlapped across counts (0.74 to 0.97 per
run). Scale the agent limit by your own full-pool size at the window ratio you serve.

## Deliverable

Port verdict (applies / re-anchored / not needed on main), the 8-sample table at two depths on both arms, the
capability probe, and a Status line back in the R9700 `CROSS-TEAM.md`.
