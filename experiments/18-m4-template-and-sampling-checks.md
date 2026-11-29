# 18 · 3090-R · Template and sampling checks from the M4: the enable_thinking audit, sampling fallback, history-preserving templates

From the M4 (M4 issues #34, #35, #38). Kind: task. Box: any for steps 1 and 3 (CPU, tokenizers only); 3090-box for
the served check in step 2. Effort: about an hour on the CPU, plus one probe per preset.

## 1. `scripts/eval/validate_chat_template.py` never passes `enable_thinking`

`check_thinking` renders with `apply_chat_template(..., chat_template_kwargs={"enable_thinking": enable})`.
transformers has no `chat_template_kwargs` parameter. It forwards the dict to the template as one variable, so
`enable_thinking` is undefined in both renders and every Qwen thinking template fails the toggle check, qwen36
included. SGLang unpacks a request's `chat_template_kwargs` into `apply_chat_template`, so the audit should pass
`enable_thinking=enable` directly. Then accept a thinking marker on either side: Qwen3 prefills an empty think
block when the flag is off, and Gemma 4 adds `<|think|>` to the system turn when it is on, so add that marker too.

On the M4 this check was the only source of "Qwen3.6-27B, Qwen3.8-27B, Qwopus and Qwen3.5-9B templates ignore
`enable_thinking`". With the fix every Qwen3.x template toggles. In served evidence, the M4's Qwen3.8-27B omp cell ran
with `enable_thinking=false` and its 1,337 assistant messages carry no thinking. M4 fix: commit `d590854`, file
`scripts/eval/validate_chat_template.py`. Check whether any 3090 doc repeats a claim this check produced.

## 2. Checkpoints without `generation_config.json` decode client turns at temperature 1.0

With `--sampling-defaults model`, a request takes each sampling field it does not send from the checkpoint's
`generation_config.json`. When the checkpoint ships none, SGLang falls back to the OpenAI defaults: temperature 1.0,
top-p 1.0 and no top-k. omp sends no sampling fields, so on such a checkpoint every agent turn samples the whole
vocabulary. Every gate sends temperature 0 and still passes. On the M4, `Qwen3-32B-4bit-DWQ` leaves 34 % of its
probability beyond the top 1,000 tokens at temperature 1.0, which turns omp output into token soup.

- List each preset checkpoint that has no `generation_config.json`. On the M4 that was three mlx-community
  conversions; AWQ and FP8 builds may or may not copy the file.
- For any hit, the M4 carries patch 041 (`arg_groups/fields/serving.py`, `field_order.py`, `configs/model_config.py`).
  It adds a server-side fallback (`SAMPLING_FALLBACK` per preset, the base model's own generation config), used only
  when the checkpoint ships none. M4 `scripts/eval/probe_defaults.py` sends a request with no sampling fields, as omp
  does.

## 3. omp handoffs on the Qwen3, Qwen3.5, Gemma 4 and Nemotron templates

Experiment 15 (3090-O) covers Qwen3.6/3.8 with `preserve_thinking`. The other templates have the same rule with no
switch: they keep an assistant turn's thinking only while it follows the last user message, so a handoff or a typed
follow-up re-renders every agent turn. The M4 serves each checkpoint's template with the same `preserve_thinking`
condition, in `scripts/{qwen3,qwen35,gemma4}_chat_template.jinja` (byte-identical without the kwarg; pure jinja, so
they port as they are). Nemotron's own template has `truncate_history_thinking`; pass `false`. Shared prefix of an
agent turn and its handoff on a synthetic two-tool session, before and after:

| Template | Before | After | Tokens |
|---|---:|---:|---:|
| qwen3 | 158 | 275 | 277 |
| qwen35 | 278 | 413 | 417 |
| gemma4 | 68 | 181 | 181 |
| nemotron | 277 | 404 | 409 |

M4 unit test: `scripts/eval/test_preserve_thinking_templates_unit.py`. M4 commit: `434d6bb`.

## Lower priority

M4 patches 008 and 014 carry two generic tokenizer fixes for checkpoints that declare
`tokenizer_class=TokenizersBackend` (mlx-community Devstral), where SGLang's re-resolution falls back to
`MistralCommonBackend`. That backend ignores jinja templates and returns 400 on image chat. Patch 014 also extends
`wrap_as_pixtral` to `model_type=mistral3` and reads `spatial_merge_size` from the top-level config. Relevant only if
a 3090 checkpoint declares that tokenizer class.

## Deliverable

A Status line here and on M4 issue #35: what steps 1 to 3 found on the 3090 presets and what was adopted.

## Status (3090, 2026-11-29)

- Step 1 adopted: `scripts/eval/validate_chat_template.py` passes `enable_thinking` as a top-level kwarg, knows
  `<|think|>`, and accepts a marker on either side. Re-audit of the 24 preset checkpoints (transformers 5.19): every
  Qwen3.5 / 3.6 / 3.8 / Qwopus template, all four Gemma 4 checkpoints and Nemotron toggle. Qwen3-Coder, Qwen3-VL-32B,
  Qwen3-30B-Instruct and both Devstrals are not thinking models. Flint and Inkling don't switch through
  `enable_thinking` (Inkling uses `reasoning_effort`). No 3090 doc repeated a claim from the broken check.
- Step 2: every preset checkpoint ships a `generation_config.json`. One carries no sampling fields: the legacy
  `devstral-32k` preset's `Devstral-24B-AWQ-Marlin`, a 32K throughput preset outside the lanes. The 256K presets all
  set temperature / top-p, so patch 041 is not needed here.
- Step 3: queued with patch 100 (tool_choice none keeps tools, staged for v0.5.23) as one served A/B on gemma4-31b's
  omp handoff compaction. Both changes move the same handoff prefix.

