# R9700 patch 153 on the 3090 serving tree: port notes

Source: `2x-R9700.../patches/153-inkling2-loopcd-hidden-cutoff-fixed-request-strength.patch`.
Target: the four files of `/home/letsrtfm/sglang-main-1129` as copied to `orig/`; result in `ported/`.
Apply from the tree root with `patch -p1 < p153-port.diff` (checked on a copy of `orig/`: result identical to `ported/`).
Nothing under the serving tree was touched; no GPU was used and no server started.

## What is in the port

| Option | Where |
|---|---|
| `SGLANG_RDNA4_INKLING_LOOPCD_MODE=hidden` | config: `loopcd` False, `loopcd_hidden` True (stock cache layout). `Inkling2CausalLLM._run_loop` keeps the first pass's `(partial, blocks)` and calls `inkling2_loopcd.contrast_hidden` ahead of the coda. The row weights come from `Inkling2ForConditionalGeneration._loopcd_hidden_weight` (strength, default 0.25; 0 on thinking rows unless `GUIDE_THINKING`). |
| `SGLANG_RDNA4_INKLING_LOOPCD_ADAPTIVE=0` | `guide_(adaptive=...)`, module constant `ADAPTIVE`. |
| `SGLANG_RDNA4_INKLING_LOOPCD_ALPHA` | `guide_(alpha=...)`, module constant `ALPHA`, validated in [0, 1). |
| `custom_params {"loopcd_strength": x}` | `SamplingBatchInfo.request_custom_params`, `_request_strengths` (called from `prepare_for_forward`), a 4096-slot device table `_loopcd_strength` read in `_loopcd`. Logit mode only, clamped to [0, 4]. |

## Deviations from R9700's hunks

1. **`sampling_batch_info.py`**: R9700 fills `request_custom_params` in the constructor call of `from_schedule_batch`. Our tree has no such constructor: the info object is long-lived and refreshed by `set_step_state(reqs)` at every launch, so the field is set there. It is therefore refreshed on decode launches too (R9700: built once per batch, dropped on filter/merge). Only extend forwards read it. `copy_for_forward` picks the field up through `_FIELD_NAMES`.
2. **`_request_strengths` early return** (ours): when no request has ever set a strength and none in this batch does, it returns before `req_pool_indices.tolist()`. R9700 reads the slots on every prefill. This keeps the prefill path free of a host read when the feature is unused.
3. **`_request_strengths` hardening** (ours): a non-dict `custom_params` entry and a NaN strength read the default.
4. **Hidden contrast location**: R9700's loop carries `(hidden, blocks)` tuples; ours carries an `Inkling2AttnResState`. The contrast writes `state.partial` and `state.blocks` in place of their tuple return. Identity (`final is first`) still marks the shared states: the prelude's blocks and the loop's input (`core_start` is block-aligned, so every pass appends the same `prelude_partial` object).
5. **Row-count guard** (ours): if the weight vector and the state disagree on rows, the forward is served without the contrast and logs once. R9700 has no guard.
6. **`self._dump("loopcd_hidden", ...)` dropped**: our tree has no layer-dump facility (`SGLANG_INKLING2_DUMP_DIR` is R9700-only). Consequently `scripts/test/inkling2_loopcd_hidden_dump_check.py` cannot be ported; the stub-layer test `RunLoopTest` covers the formula at the coda input instead.
7. **`_loopcd_rows` helper not added**: R9700 factors the mode-to-layout logic into `_loopcd_rows` for the hidden weight only (their `_loopcd` does not use it). Inlined into `_loopcd_hidden_weight`, with our `.view(-1)` calls and a None check on `input_ids` / `positions`.
8. **Disagreement gate kept and combined** (ours): `guide_` still applies `GATE=disagree` after the weight is computed (fixed or adaptive, scalar or per row). A row the gate switches off is also exempt from the plausibility cutoff, so it serves the stock logits. The banner keeps the gate text and gains " fixed" and the cutoff. `MODE=hidden` with `GATE` set raises at model construction, beside R9700's LAZY / DEBUG check.
9. **Vocabulary columns**: unchanged. Our `_loopcd` slices logits and reference to the real vocabulary before `guide_`, so the cutoff never sees the padding.
10. **Table registration guard**: `text_config.loopcd and self.llm is not None` (our encoder-only build has no LLM).
11. Formatting follows our tree (wrapped calls, `[3090, R9700 patch 153]` tags).

Not changed on purpose (R9700 behaviour kept): with `ALPHA > 0`, a request strength of 0 still gets the cutoff, so it is not bit-identical to stock. An invalid `MODE` or `ALPHA` value raises at import even with LoopCD off (as `DEBUG` already does). `ADAPTIVE`, `ALPHA` and the request strength are ignored in hidden mode.

## Inertness

- No LoopCD env: `loopcd` and `loopcd_hidden` are False, no table is registered, `_request_strengths` returns on its first line, the forward's two new branches are skipped. The only live change is `request_custom_params` being set (None unless a request carries custom params) in `set_step_state`.
- `SGLANG_RDNA4_INKLING_LOOPCD=1` alone: `guide_` now receives the per-row table values (all `STRENGTH`). Checked bit-identical to the pre-port `guide_` on CPU, with and without the gate and the thinking mask.

## Verified on CPU

- `ast.parse` on the four files.
- Import of `sglang.srt.models.inkling2`, `...inkling_common.inkling2_loopcd`, `...sampling.sampling_batch_info`, `...configs.inkling2` from a full-copy overlay (`overlay/`, 202 MB) with: no env; `LOOPCD=1`; `LOOPCD=1 MODE=hidden`; `LOOPCD=1 ADAPTIVE=0 ALPHA=0.1 GATE=disagree`. Decorator check: `ProcessorEntry` and `SamplingBatchInfo` are still dataclasses, the model classes still `nn.Module`. `MODE=bogus` and `ALPHA=1.5` raise as intended.
- `test_p153_port.py`: 24 tests, all pass. R9700's `GuideTest`, `GuideOptionsTest`, `ContrastHiddenTest` verbatim (15 tests) plus 9 of ours: parity with `orig/`, gate with the new options, config flags and layout, `set_step_state`, `_request_strengths`, `_run_loop` on stub layers, `_loopcd_hidden_weight` across prefill / decode / verify.

Run: `CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONPATH=<p153>/overlay ORIG_LOOPCD=<p153>/orig/python/sglang/srt/models/inkling_common/inkling2_loopcd.py ~/miniforge3/envs/sglang-main-1129/bin/python <p153>/test_p153_port.py`

## Not verified (needs a GPU boot)

- Any real forward: the model was never constructed. `register_buffer` placement under the loader's device context, and TP=2 (each rank keeps its own table).
- CUDA graph capture with the new ops: the table gather in the decode / verify / prefill graphs (patch 003 buckets with sentinel slots), `torch.full` + `ThinkingState.rows` + the FP32 contrast inside hidden-mode graphs, and that the first hidden-mode forward is eager (the `_thinking_state` assert).
- Hidden mode end to end: stock KV pool size and decode speed, prefill-vs-decode coda KV agreement, the multimodal embed path, `input_embeds` rows.
- Hidden mode with DSpark: the aux captures of coda visits and the final hidden now carry the contrasted state, which the draft was not trained on; acceptance rate is unknown. R9700's receipt does not cover our draft.
- Per-request strength through the HTTP path (`custom_params` reaching `Req.sampling_params` on a chat completion), and under prefix-cache hits / chunked prefill.
- R9700's dump check (item 6) and their gate script have no equivalent run here.
- Quality of any of the four options on this stack.
