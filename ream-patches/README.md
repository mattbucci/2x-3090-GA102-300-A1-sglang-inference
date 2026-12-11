# REAM patches

Patches applied on top of [Samsung SAIL `merge.py`](https://github.com/SamsungSAILMontreal/ream)
(upstream commit `84a3030`) by `scripts/quantize/run_ream_qwen3moe.sh` and
`scripts/quantize/run_ream_gemma4.sh` before invoking the merger.

Same workflow as the top-level `patches/` dir for SGLang and `llmcompressor-patches/`
for llmcompressor: each `NNN-*.patch` is a `git diff` against the upstream tree with the
lower-numbered patches applied, and they are applied in numeric order during the REAM run.

REAM is **not vendored under `components/`** — the wrappers expect a clone in
`${REAM_REPO:-/tmp/ream_repo}` and apply every patch here to that clone before `exec`ing
`merge.py`. Both wrappers apply all patches; 002 does nothing for non-Gemma models.

## Patches

| # | Title | Why |
|---|-------|-----|
| 001 | `merger-skip-hid-act-and-checkpointing` | Two changes against the upstream merger: (a) **Skip `expert_outs['hid_act']` collection when `--merging none`** — REAP-saliency-only mode never uses the activation tensor for merging, but upstream still appends to the list on every forward pass, leaking 12+ GB CPU RAM at Coder-30B-class scale. (b) **Add crash-recovery args** `--calibration_data_size`, `--checkpoint_dir`, `--checkpoint_every`, `--resume_from` so a 10+ hour merge can resume from a partial checkpoint instead of restarting from layer 0. Both are pure additions; upstream behavior is preserved when the new flags aren't passed and `--merging` isn't `none`. |
| 002 | `gemma4-arch` | **Gemma 4 MoE support** (gemma-4-26B-A4B). Upstream assumes the Qwen layout, where `layers[i].mlp` is the MoE block with `gate` and `experts`. In Gemma 4 `layers[i].mlp` is a dense MLP that runs next to the MoE, the experts are fused tensors on the decoder layer (`experts.gate_up_proj [E, 2I, H]`, `experts.down_proj [E, H, I]`), and the router (`router.proj [E, H]`) has its own input normalisation plus a `router.per_expert_scale [E]` on the routing weights. The patch adds `ream/gemma4.py`, an adapter that presents the model to the unchanged Merger under the names it expects, and small guarded call-outs in `merge.py`, `ream/merger.py` and `ream/moe_utils.py` (`hasattr`/`getattr` on the adapter's `ream_*` methods, so other models take the upstream path; a tiny Qwen3 MoE merge is bit-identical with and without the patch). Details below. |

### 002: what the Gemma 4 path does

- **Detection** by `config.model_type` (`gemma4` / `gemma4_text`) of the loaded model, not by the
  model path. `AutoModelForCausalLM` loads `gemma4` as `Gemma4ForConditionalGeneration`, so the
  vision tower is loaded and saved with the merged model; no `merge_vision_weights.py` step.
- **Forward** layer by layer as `Gemma4TextModel.forward` does it: sliding / full attention masks
  and rotary embeddings per layer type, built per chunk. Calibration sequences must be padded on
  the right. Models with per-layer inputs or KV-sharing layers are refused.
- **Saliency and grouping** are REAM's, on the stock router's scores and on every expert's output
  for the experts' own input (the router and the experts read different tensors in Gemma 4).
- **Merging** is REAM's permutation alignment and saliency-weighted average on the fused tensors
  (the Qwen3.5 code path). `per_expert_scale` is treated as part of `down_proj` while measuring and
  merging, then divided back out by the scale of the expert that survives the group; experts kept
  without merging are restored bit for bit. `REAM_GEMMA4_FOLD_SCALE=0` averages raw `down_proj`.
- **Router**: as for Qwen, the rows of the kept experts stay and the rows of merged-away experts
  are dropped; `per_expert_scale` is cut the same way. `router.scale` and everything outside
  router/experts is untouched.
- **Output**: `text_config.num_experts` is updated; the tokenizer, chat-template and processor
  files are the source model's files byte for byte (local source model; upstream's
  `tokenizer.save_pretrained` rewrites `tokenizer_config.json` and writes no processor config);
  `ream_merge_report.json` records kept experts, groups and saliency per layer.
- **Checkpoints**: `--checkpoint_dir` works as in 001. `--resume_from` restores the merged layers
  from the checkpoint tensors (the stock loader would re-initialise them, since a mid-merge
  checkpoint has two expert counts under one `num_experts`).
- **Calibration data**: file suffix `gemma4`; REAM ships none for this tokenizer, so
  `run_ream_gemma4.sh prepare-calibration` re-tokenises the shipped Qwen3 batches
  (`scripts/quantize/prepare_ream_gemma4_calibration.py`).

Tests, both CPU-only: `scripts/quantize/test_ream_gemma4_miniature.py` (tiny Gemma 4 model
through the wrapper, plus the Qwen regression) and
`scripts/quantize/check_ream_gemma4_layout.py` (safetensors headers, config and tokenizer files
of the real checkpoint against the layout above, no tensor data; also prints the merged size and
an estimate of the memory a merge needs).

## Apply

The wrappers do this automatically. Manually:

```bash
cd "$REAM_REPO"  # default /tmp/ream_repo, at upstream commit 84a3030
for p in "<repo>/ream-patches/"*.patch; do git apply "$p" || echo "WARN: $(basename "$p") failed"; done
```

## Add a new patch

1. Apply the existing patches to a clean clone and commit that as a baseline, then edit.
2. `cd $REAM_REPO && git add -N <new files> && git diff <baseline> > <repo>/ream-patches/NNN-short-name.patch`
3. Keep every hunk at least four lines away from the hunks of the other patches. The wrappers
   decide "already applied" per patch with `git apply --reverse --check`, which fails for an
   earlier patch as soon as a later one changes its hunks or their three lines of context.
   `run_ream_gemma4.sh` also stops when that check fails for 002, so that a clone patched with an
   older 002 is not used; after changing a patch, reset the clone
   (`git -C $REAM_REPO checkout 84a3030 -- . && rm -f $REAM_REPO/ream/gemma4.py`).
4. Add a row to the table above describing the change and the reason.
5. Validate: `scripts/quantize/test_ream_gemma4_miniature.py` runs both wrappers' code paths on
   tiny models, including a second run on an already patched clone.
