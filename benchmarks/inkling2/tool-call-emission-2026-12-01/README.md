# inkling2-mini: tool-call emission (2026-12-01)

Community reports on other stacks have the model planning a tool call and not emitting it, or writing it as text,
with `tool_choice=required` recovering most. On this serve (shipped preset, `--tool-call-parser inkling2`, sampled as
served) 50 coding-agent requests that need a tool (`toolcall.py`, three tools) return:

| tool_choice | structured call | valid name and JSON arguments | call written as text | length cut-offs |
|---|---|---|---|---|
| auto | 50 / 50 | 50 | 0 | 0 |
| required | 50 / 50 | 50 | 0 | 0 |

No gap here: nothing to change in the preset or the omp lane.
