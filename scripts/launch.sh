#!/bin/bash
# Unified model launcher for SGLang on 2x RTX 3090 (48GB total)
#
# Usage:
#   ./scripts/launch.sh <model> [options]
#   ./scripts/launch.sh devstral
#   ./scripts/launch.sh coder-30b --context-length 16384
#   ./scripts/launch.sh gemma4 --port 8000
#   MODEL=/path/to/weights ./scripts/launch.sh devstral
#
# Models (all TP=2 / 48 GB; matrix work runs --context-length 262144 --max-running 1):
#
# Dense:
#   devstral / devstral-32k                  Devstral-Small-2-24B AWQ (262K / 32K)
#   qwen35-dense                              Qwen3.5-27B Dense AWQ
#   qwen38 / qwen38-27b                       Qwen3.8-27B Dense hybrid VL (video, MTP)
#   qwopus38 / qwopus38-27b                   Qwopus3.8-27B-Coder-Flash (Qwen3.8 coding SFT, same stack)
#   qwen36-dense / qwen36-27b                 Qwen3.6-27B Dense AWQ (native)
#   qwen36-dense-ct                           Qwen3.6-27B Dense compressed-tensors
#   gemma4-31b                                Gemma 4 31B Dense AWQ (thinking+image+video)
#   qwen3-vl-32b                              Qwen3-VL-32B Dense (VL)
#
# MoE (R9700 team is actively recalibrating MoE checkpoints):
#   qwen3-ream                                Qwen3-30B-Instruct-2507-REAM (96 exp)
#   coder-30b / coder-30b-eval                Qwen3-Coder-30B-A3B (128 exp)
#   coder-reap-25b / coder-reap-30b           Qwen3-Coder-30B-A3B-REAP (96 exp)
#   coder-30b-ream                            Qwen3-Coder-30B-A3B-REAM (96 exp)
#   qwen35-moe                                Qwen3.5-28B-A3B-REAP (205 exp)
#   qwen36                                    Qwen3.6-35B-A3B (256 exp, thinking+vision)
#   qwen36-ream                               Qwen3.6-REAM-A3B (192 exp)
#   qwen36-vl-reap                            Qwen3.6-VL-REAP-26B-A3B (192 exp, VL)
#   gemma4                                    Gemma 4 26B MoE (103 exp)
#   flint                                     Flint 40B-A2B (256 exp top-6 + shared, SWA+sinks, thinking+tools)
#
# Note: 80B+ models (coder-next, glm45-air) do NOT fit in 48GB VRAM.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# --- Defaults (overridden by model preset, then by CLI flags) ---
MODEL="${MODEL:-}"
TOKENIZER=""
# QUANT default is set by the per-preset block below so presets that use
# `${QUANT:-X}` can honor an env override. Presets that hardcode `QUANT="X"`
# ignore env by design (most do — their weight format is fixed).
QUANT="${QUANT:-}"
# Capture env-provided values BEFORE applying global defaults, so presets
# can do `CTX="${_ENV_CTX:-4096}"` and have the env override take precedence.
# Without this, the global default below (e.g. CTX=32768) would shadow the
# `:-` fallback inside the preset case-block. KV_DTYPE was already on this
# pattern; CTX/MEM/MAX_RUNNING/CHUNKED added 2026-05-01 after the
# qwen3-vl-32b preset edit revealed the gotcha. DTYPE added 2026-05-03 for
# gemma4 (BF16 required to avoid SigLIP vision tower NaN on FP16).
_ENV_KV_DTYPE="${KV_DTYPE:-}"
_ENV_CTX="${CTX:-}"
_ENV_MEM="${MEM:-}"
_ENV_MAX_RUNNING="${MAX_RUNNING:-}"
_ENV_CHUNKED="${CHUNKED:-}"
_ENV_DTYPE="${DTYPE:-}"
DTYPE="${_ENV_DTYPE:-float16}"
CTX=32768
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"
MEM=0.85
MAX_RUNNING=32
CHUNKED=4096
DECODE_STEPS=4
CUDA_GRAPH=""
MAMBA_CACHE=""
CHAT_TEMPLATE=""
REASONING=""
THINK_DEFAULT=""   # JSON for --default-chat-template-kwargs (thinking models whose template defaults thinking OFF)
OVERLAP=""
WARMUP=""
WATCHDOG=600
TP=2
EXTRA_ARGS="${EXTRA_ARGS:-}"
# [069] Load-time INT8 lm_head (GPTQ-Marlin W8A16) for checkpoints that ship a bf16
# head — every AWQ ship here. Default ON since 2026-10-31: +1..6 % decode fleet-wide
# (qwen38 +5.6 / +5.2 / +4.1 % at 1K / 32K / 262K) at receipt-grade quality parity
# (eval_and_chart bf16-vs-int8, five presets, MMLU within noise, HumanEval identical;
# receipt benchmarks/quality/lm-head-int8-2026-10-31.md). Special-token rows stay bf16
# (SGLANG_LM_HEAD_INT8_EXACT_SPECIALS=1); SGLANG_LM_HEAD_INT8_GROUP=-1|32|64|128.
# Tied heads (Gemma 4) need SGLANG_LM_HEAD_INT8_UNTIE=1 (patch 084, set per preset: an INT8
# copy of the head, the embedding stays dense). SGLANG_LM_HEAD_INT8=0 disables; nemotron3-omni pins it off.
export SGLANG_LM_HEAD_INT8="${SGLANG_LM_HEAD_INT8:-1}"
# patch 072 (2026-11-01): exact incremental tokenization for append-only chat prompts — the
# server re-encoded the whole conversation every turn (Flint 1.7 us/token: 415 ms of a 466 ms
# turn at 253K). Reuses the previous prompt's ids up to the last special-token boundary of the
# shared prefix and encodes only the tail; the guard disables itself on tokenizers it cannot
# prove exact (Devstral's tekken backend). Agentic 1-token turn at 197K: Flint 331 -> 90 ms,
# qwen38 364 -> 142 ms. 0 disables; SGLANG_INCREMENTAL_TOKENIZE_VERIFY=1 cross-checks every call.
export SGLANG_INCREMENTAL_TOKENIZE="${SGLANG_INCREMENTAL_TOKENIZE:-1}"

# --- Model presets (tuned for 48GB total VRAM) ---
apply_preset() {
    case "$1" in
        devstral)
            # patch 071 W4A8 prefill: OFF here (2026-11-02). TTFT would be -35 % @32K / -25 % @131K
            # and the 131K needle is 3/3 on the INT8 arm, but the 256K reasoning probe through the
            # path reads 100 % off -> 0 % on at 143K actual (multikey + vartrack + aggregate all
            # wrong; Mistral-arch activations do not survive per-token INT8 at depth). Repeat in
            # flight (chain17); opt in with SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS=2048.
            # Devstral-Small-2-24B-Instruct-2512 — in-house BF16->GPTQ->AWQ rebuild
            # (mattbucci/Devstral-Small-2-24B-AWQ). The community AWQ degenerated on
            # tool prompts (under-calibrated [TOOL_CALLS] pathway); this rebuild adds
            # function-calling calibration (code_vision_tools recipe). 3/3 PASS
            # basic+tool_call+vision on v0.5.12 (2026-05-28).
            # Uses the canonical Mistral template (with BOS) from devstral2_chat_template.jinja —
            # serving must match the template the model was calibrated with, else the
            # tool pathway degenerates. 2026-05-31: switched the DEFAULT from the EMBEDDED
            # template to scripts/devstral2_chat_template.jinja (R9700 fix) because the
            # upstream embedded template carries an alternation guard that 400s opencode-
            # style agentic flows ([user, assistant(tool_call), tool, user] is mis-counted
            # as user→user and raises "roles must alternate"). The R9700 fix drops the
            # guard ONLY; the formatting loop is identical. Override with
            # DEVSTRAL_CHAT_TEMPLATE="--chat-template <file>".
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Devstral-Small-2-24B-AWQ}"
            QUANT="${QUANT:-awq_marlin}"
            # 2026-05-31: CTX bumped 131K -> 262144 (full native max). Prior 131K
            # was a conservative cap citing "BF16 vision tower eats KV"; VRAM
            # math doesn't actually require that at FP8 KV defaults:
            #   AWQ weights      ~7 GB/card
            #   FP8 KV @ 256K    ~5 GB/card  (40 KB/tok at fp8_e4m3, halved vs BF16)
            #   vision tower     ~2.5 GB total (Pixtral, kept FP16)
            #   cuda graphs      ~1 GB/card
            #   = ~15.5 GB/card, MEM=0.85 budget is 20.4 GB → ~5 GB headroom.
            # To serve shorter, override with CTX=131072 (env).
            CTX=262144; MEM=0.90; MAX_RUNNING=1; CHUNKED=8192  # MEM 0.85->0.90 (A4): 172K->202K KV, gate 3/3 + tooluse 1.0@132K true
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1"
            CHAT_TEMPLATE="${DEVSTRAL_CHAT_TEMPLATE:---chat-template $SCRIPT_DIR/devstral2_chat_template.jinja}"
            WARMUP="--skip-server-warmup"
            # 2026-05-31: --sampling-defaults model. The model's recommended
            # temperature 0.15 locks Devstral-2 into in-context repetition
            # loops on agentic tool-calling (django-10914: 412 identical glob
            # calls -> timeout-empty; locks in by ~4 repeats, no penalty
            # escapes it). generation_config.json now ships temperature=0.5
            # + repetition_penalty=1.1 (R9700 commit ca22ed8 + HF c0451ce).
            # --sampling-defaults model makes SGLang fill these in when the
            # caller (opencode etc.) omits them — opencode does omit, so this
            # is load-bearing for SWE-bench cycles. Verified empirically:
            # devstral baseline-opencode 2/4 EMPTY at 1300-1400s near-timeout
            # before this fix landed.
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser mistral --sampling-defaults model"
            ;;
        devstral-32k)
            MODEL="${MODEL:-$MODELS_DIR/Devstral-24B-AWQ-Marlin}"
            QUANT="awq_marlin"
            CTX=32768; MEM=0.90; MAX_RUNNING=64; CHUNKED=8192
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser mistral"
            ;;
        coder-30b)
            # Repointed 2026-05-01 from local Apr-17 self-built AWQ-Marlin to the
            # CT→AWQ-Marlin conversion of `mattbucci/Qwen3-Coder-30B-A3B-AWQ`
            # (R9700-team's Apr-29 calibration). Same Marlin format, newer recipe.
            # Source: hf-mattbucci/Qwen3-Coder-30B-A3B-AWQ (CT format).
            # Conversion: scripts/quantize/convert_moe_ct_to_awq.py --group-size 128.
            #
            # 2026-05-07: bake --cuda-graph-backend-prefill disabled. Capability sweep
            # found the awq_marlin MoE inference path on TP=1 with piecewise
            # CUDA graph capture takes >>120s for a 20-token completion (GPU
            # at 100% util but throughput collapses to ~1 tok/s from a normal
            # ~80 tok/s). Disabling piecewise CUDA graph drops a 20-token
            # /v1/chat/completions to <1s; full validator basic check at 3.9s
            # (was 0/1 / 120s timeout). Same kernel path is fine on TP=2 with
            # piecewise enabled (where the preset was originally tuned), but
            # TP=1 either needs piecewise off or further investigation of the
            # awq_marlin MoE replay path. Tracked in README Known Issues.
            # 2026-05-26: the intended native AWQ-Marlin-from-CT checkpoint was
            # never built; point at the on-disk CT dir and serve as
            # compressed-tensors (Qwen3MoeForCausalLM CT loads cleanly on
            # v0.5.12 — the w2_weight_packed bug is qwen3_5-only). coder-30b-eval
            # is the 256K eval-tuned sibling on the same model.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-Coder-30B-A3B-AWQ-CT}"
            QUANT="${QUANT:-compressed-tensors}"
            # 2026-05-31: CTX bumped 16K -> 262144 (full model max). The prior
            # 16K + MAX_RUNNING=32 was throughput-tuned for batch decode at
            # short ctx; AWQ-int4 + 2x24GB easily fits 256K (R9700 runs this
            # same model class at FP8 / 256K on their 32GB cards — INT4 has
            # half the weight bytes so headroom is comfortable). Override for
            # short-ctx batch benchmarks via `CTX=16384 MAX_RUNNING=32 ./launch.sh coder-30b`.
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=4096; DECODE_STEPS=8
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1"
            EXTRA_ARGS="${EXTRA_ARGS:-} --cuda-graph-backend-prefill disabled --tool-call-parser qwen3_coder"
            # SPEC_DECODE opt-in: EAGLE3 spec-decode (validated 2026-05-29:
            # 1.65x decode, 185.5 -> 306.0 tok/s, accept_len 4.12 on the wider
            # ladder). MEM 0.85 -> 0.70 to fit draft + cuda graphs at TP=2 on
            # 24GB cards (R9700's full ladder topk16/draft32 OOMs ours; our
            # steps=4/topk=4/draft=8 is the sweet spot that fits). EAGLE3 needs
            # native AWQ (awq_marlin), so callers must also set QUANT=awq_marlin
            # (the preset default is compressed-tensors). Same gate as qwen36.
            # CTX overrides down to 16K under SPEC_DECODE since the draft +
            # cuda graphs don't fit 256K on 24GB cards.
            if [[ -n "${SPEC_DECODE:-}" ]]; then
                MEM=0.70
                CTX=16384
                EXTRA_ARGS="$EXTRA_ARGS \
                    --speculative-algorithm EAGLE3 \
                    --speculative-draft-model-path $MODELS_DIR/drafts/eagle3-coder30b \
                    --speculative-draft-model-quantization unquant \
                    --speculative-num-steps 4 \
                    --speculative-eagle-topk 4 \
                    --speculative-num-draft-tokens 8 \
                    --speculative-attention-mode decode"
            fi
            # NGRAM=1 spec-decode is wired once, post-preset, for the whole
            # pure-attention coder fleet (see after the case) — not per-preset.
            ;;
        coder-30b-eval)
            # SWE-bench eval preset: 256K + single-batch CUDA graph, mirrors
            # `coder-reap-25b` so the two models can be benched apples-to-apples.
            # mattbucci/Qwen3-Coder-30B-A3B-AWQ ships compressed-tensors format,
            # not the native AWQ-Marlin layout the local AWQ-Marlin dir uses.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3-Coder-30B-A3B-AWQ}"
            QUANT="compressed-tensors"
            CTX=262144; MEM=0.90; MAX_RUNNING=1; CHUNKED=4096; DECODE_STEPS=8
            # 2026-11-02: prefill CUDA graph (breakable, bs-1 captures for 8-128-token
            # extends) — agentic 1-token turn 84 / 108 -> 63 / 84 ms at 131K / 197K,
            # 64-token 67 / 84 -> 58 / 77 ms (smaller cut than the DeltaNet presets: the
            # Marlin-MoE experts sit outside the breakable graph); MMLU 50/57, HE 30/30,
            # needle 3/3, caps 2/2; capture fit with 1.9 GB free at MEM 0.85
            # (benchmarks/profiling/multiturn-cache-2026-11-01/).
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill 128"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            ;;
        coder-reap-25b|coder-reap-30b)
            # 2026-05-14: SWAPPED from Cerebras pre-pruned 25B-AWQ to R9700's
            # in-house Qwen3-Coder-30B-A3B-REAP-AWQ (HF commit d09a18c). Built
            # end-to-end from upstream Qwen/Qwen3-Coder-30B-A3B-Instruct BF16
            # via R9700's homegrown pure-pytorch REAP (no vLLM dep): saliency
            # = Σ_t(gate_t × ‖down_proj_E(x)‖₂) on 1024 evol-codealpaca samples;
            # 128→96 experts/layer (per-layer survivor lists, NOT uniform);
            # then GPTQ W4A16 group_size=128 on code+thinking+math+chat mix
            # with moe_calibrate_all_experts=True. Replaces the broken
            # 2026-04-29 Cerebras-pre-pruned ship per "build-from-scratch"
            # rule. The "25b" alias is kept for backward compat but the model
            # is now 30B-base reduced to 96 experts.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3-Coder-30B-A3B-REAP-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.90; MAX_RUNNING=1; CHUNKED=4096; DECODE_STEPS=8
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1"
            EXTRA_ARGS="${EXTRA_ARGS:-} --cuda-graph-backend-prefill disabled --tool-call-parser qwen3_coder"
            ;;
        coder-30b-ream)
            # Qwen3-Coder-30B-A3B-REAM-AWQ — Samsung SAIL REAM merge of the
            # Coder-30B-A3B MoE down to 96 experts (~23B params). Native AWQ
            # format. Distinct from `coder-reap-25b` (Cerebras prune of the
            # same coder base) and from `coder-30b` (full 128-expert base
            # in awq_marlin) and `coder-30b-eval` (CT format of base).
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3-Coder-30B-A3B-REAM-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.90; MAX_RUNNING=1; CHUNKED=4096; DECODE_STEPS=8
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1"
            EXTRA_ARGS="${EXTRA_ARGS:-} --cuda-graph-backend-prefill disabled --tool-call-parser qwen3_coder"
            ;;
        gemma4)
            # Env hooks shared by all gemma presets (default off/graphs-on):
            #   _ENV_GEMMA_GRAPH="--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled"
            #     — serve graphs-off (eager) e.g. for the decode-topk pre-check.
            #   _ENV_GEMMA_TOPK="--decode-topk-pages 256 --decode-topk-page-size 64"
            #     — patch 059 sparse-KV decode: 2.03x @262K on gemma4-31b, opt-in
            #       because graphs-on wins below the ~80-90K crossover. See README
            #       Decode ideas + benchmarks/gemma-topk-port/verdict.md.
            #   GEMMA_KV_SPLITS=64 (CUDA default 8) — --triton-attention-num-kv-splits,
            #     the deep-decode lever for every triton-backend preset (2026-10-22):
            #     the triton decode kernel's grid is batch x kv-heads-per-rank x
            #     splits; at M=1 / TP=2 Gemma 4 has 4 (26B/12B/21B) or 8 (31B) KV
            #     heads per rank, so 8 splits = 32-64 CTAs on 82 SMs and every
            #     full-attention layer walks 262K tokens in 8 serial chunks. 64 vs
            #     128 bracketed on all four presets; 64 wins or ties everywhere:
            #     @261,916 actual gemma4 24.2 -> 58.3, gemma4-31b 12.9 -> 29.6,
            #     gemma4-12b 17.5 -> 57.7, gemma4-21b-reap 24.0 -> 58.3 tok/s; 1K
            #     within 1 %, 32K +18-47 %. SWA layers size their own splits from
            #     the window (unaffected); prefill untouched. Beats the opt-in
            #     decode-topk lever at depth with exact attention (gemma4-31b 29.6
            #     vs 26.2). Receipts benchmarks/regression/<preset>-2026-10-22-kv{64,128}.json,
            #     benchmarks/gemma4-kv-splits-2026-10-22.md.
            # Gemma 4 26B MoE AWQ — repointed 2026-05-09 to canonical HF mirror
            # post patch 023 (gemma4-moe-mlp-no-quant-config) detection upgrade,
            # which routes the dense MLP to AWQ when the checkpoint has
            # quantized mlp.*.qweight (HF mirror + 21B-REAP-v3b case) and to
            # BF16 only when the calibration recipe explicitly ignores mlp.*.
            # Validator 4/4 PASS (basic + thinking + content-aware vision +
            # video) 2026-05-09 with v0.5.11 + patch 023 detection.
            # Same head_dim=256 / Ampere FP8 incompat as gemma4-31b (FlashInfer
            # rejects head_dim=256, triton rejects FP8 E4M3 KV on sm_86) — fix
            # combo: triton attn + KV_DTYPE=auto + bf16. CUDA graphs ENABLED 2026-06-10
            # Patches 024 (vision/audio towers no quant_config) + 025/026 also
            # apply.
            #
            # IMPORTANT: requires checkpoint config arch=Gemma4ForConditionalGeneration
            # (multimodal route). With Gemma4ForCausalLM the language model loads
            # text-only and image_url payloads silently degrade.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/gemma-4-26B-AWQ}"
            REASONING="--reasoning-parser gemma4"
            # Gemma 4 templates render thinking OFF unless enable_thinking is
            # true; no agentic scaffold sends it. Server default = thinking on
            # (per-request chat_template_kwargs still win: setdefault merge).
            THINK_DEFAULT="${THINK_DEFAULT:-{\"enable_thinking\": true}}"
            KV_DTYPE="${_ENV_KV_DTYPE:-auto}"
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            # 2026-05-31: CTX bumped 16K -> 262144 (model card native max).
            # Prior 16K was set 2026-05-09 to clear validator thinking probe
            # (`check_thinking` sends max_tokens=4096); the 16K default became
            # the de-facto cap but the model has no architectural reason to
            # stay there. R9700 runs gemma-4-26B at FP8 / 32-64K (torch_native
            # is their SWA limit) — we have triton + AWQ-int4 (half weight
            # bytes) so 256K fits comfortably on 2x24GB.
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=4096  # graphs capture fine at 0.85 with the full 652K pool (B1 G receipt)
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            #  * patch 070 (2026-11-01): <= 64-token follow-up turns on a cached prefix run the
            #    512-wide global layers through the split-KV kernel in 16-row chunks: 1-token
            #    turn 197 -> 59 ms @140K, 310 -> 65 ms @233K; 16-64-token turns 408 -> 221-247
            #    @140K, 678 -> 370-391 @233K. Needle: filler 250K 3/3, natural 131K 3/3 (the
            #    26B's natural-text 238K band is a model property, 6/6 on the filler either way).
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS:-64}"
            # 2026-11-02: prefix-aware cap — once the cached prefix is >= 32K the route takes turns of
            # up to 128 new tokens (tool results); 128-token turn at 131K / 197K: gemma4-31b 273 -> 190 /
            # 382 -> 254 ms, flint 136 -> 105 / 194 -> 121 ms; 64/96-token turns and <32K unchanged;
            # needle outputs identical. 0 keeps the single cap.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP:-128}"
            # One-pass prefill route (patch 080): extends of >= 257 rows on the 512-wide global-attention
            # layers run flashinfer's paged prefill over the bf16 pool (SWA layers stay on Triton). Cold TTFT
            # 7.3 -> 6.1 s at 32K, 55.2 -> 35.6 s at 131K, 173.0 -> 99.1 s at 250K, TPOT unchanged; two-pass
            # gate: MMLU 288 vs 286 of 342, HumanEval 308 vs 305 of 328, needle band 10/10 vs 9/10, caps
            # 5/5. The first routed request per JIT cache pays a one-time flashinfer compile. 0 disables.
            export SGLANG_EXTEND_FLASHINFER_MIN_ROWS="${SGLANG_EXTEND_FLASHINFER_MIN_ROWS:-257}"
            # patch 084 (2026-11-13): INT8 copy of the tied output head — the bf16 head gemv
            # over the vocab shard was 13-17 % of the decode step. Costs the INT8 copy in VRAM
            # (pool stays above 262,144). Parity gate on vs off in one session. 0 disables.
            export SGLANG_LM_HEAD_INT8_UNTIE="${SGLANG_LM_HEAD_INT8_UNTIE:-1}"
            # Patch 089: block-parallel KV index gather, +0.7..1.1 % decode at 262K on the Gemma 4 triton
            # presets (indices identical; greedy needle cell-identical on vs off). 0 = serial.
            export SGLANG_KV_INDEX_TOKEN_BLOCKS="${SGLANG_KV_INDEX_TOKEN_BLOCKS-1}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --attention-backend triton ${_ENV_GEMMA_GRAPH:---cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled} --tool-call-parser gemma4 ${_ENV_GEMMA_TOPK:-} --swa-full-tokens-ratio 0.0625 --triton-attention-num-kv-splits ${GEMMA_KV_SPLITS:-64}"
            # [095] decode-time int4 MoE GEMV (one program per routed row, no padded M tile):
            # 91.4 -> 116.4 tok/s at 262K, 149 -> 225 at 1K; gate at parity (needle 14/15 vs 13/15). 0 = Triton path.
            export SGLANG_MOE_GEMV_INT4="${SGLANG_MOE_GEMV_INT4:-1}"
            ;;
        gemma4-21b-reap)
            # Gemma 4 21B REAP AWQ — Cerebras-style expert prune of the 26B
            # parent (smaller A4B-class MoE). Same Gemma 4 architecture as the
            # 26B preset above — patch 023's MLP quant detection was designed
            # to route both the 26B HF mirror AND the 21B-REAP-v3b checkpoint
            # through the same AWQ path. Reuses every gemma4 serving flag:
            # bf16 dtype (SigLIP vision tower NaNs in fp16), triton attention
            # (head_dim=256 FlashInfer-unsupported on sm_86), gemma4 reasoning
            # + tool-call parsers, CUDA graphs ON (bs=1 capture — the 2026-06-10
            # sprint falsified "triton SWA can't capture"; graphs were the whole
            # Gemma decode gap), --swa-full-tokens-ratio 0.0625 (the 26B's
            # right-sizing; default 0.8 starves the full pool). The 21B-REAP
            # weights are ~10 GB (vs 26B's 13 GB) so KV headroom is wider at
            # TP=2. Model card: mattbucci/gemma-4-21B-REAP-AWQ (commit a31a584
            # v3b, regex-ignore recal post the May-7 v2 audit disaster).
            # If not yet downloaded locally:
            #   hf download mattbucci/gemma-4-21B-REAP-AWQ \
            #     --local-dir /data/models/hf-mattbucci/gemma-4-21B-REAP-AWQ
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/gemma-4-21B-REAP-AWQ}"
            REASONING="--reasoning-parser gemma4"
            # Gemma 4 templates render thinking OFF unless enable_thinking is
            # true; no agentic scaffold sends it. Server default = thinking on
            # (per-request chat_template_kwargs still win: setdefault merge).
            THINK_DEFAULT="${THINK_DEFAULT:-{\"enable_thinking\": true}}"
            # fp8_e5m2 KV + the 64 x 8 grouped decode tile (as on gemma4-12b / gemma4-31b): 71.0 -> 83.3 tok/s @262K,
            # pool 619K -> 1.24M tokens; gate at parity vs fp16 (task-first natural-haystack needle 45/52 both,
            # MMLU 49 vs 47 of 57, HumanEval 29/30 both, caps 5/5, 256K reasoning 56 vs 67 %). The 26B MoE loses
            # retrieval under the same dtype and stays on bf16. KV_DTYPE=auto restores fp16.
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"
            export SGLANG_TRITON_DECODE_GROUPED_BLOCK_N="${SGLANG_TRITON_DECODE_GROUPED_BLOCK_N:-64}"
            export SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS="${SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS:-8}"
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=4096
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            # One-pass prefill route (patch 080): extends of >= 257 rows on the 512-wide global-attention
            # layers run flashinfer's paged prefill over the bf16 pool (SWA layers stay on Triton). Cold TTFT
            # 7.4 -> 6.2 s at 32K, 55.8 -> 36.2 s at 131K, 174.9 -> 101.6 s at 250K, TPOT unchanged; two-pass
            # gate: MMLU 274 vs 275 of 342, HumanEval 304 vs 305 of 328, needle band 7/10 both arms, caps
            # 5/5. The first routed request per JIT cache pays a one-time flashinfer compile. 0 disables.
            export SGLANG_EXTEND_FLASHINFER_MIN_ROWS="${SGLANG_EXTEND_FLASHINFER_MIN_ROWS:-257}"
            # patch 084 (2026-11-13): INT8 copy of the tied output head — the bf16 head gemv
            # over the vocab shard was 13-17 % of the decode step. Costs the INT8 copy in VRAM
            # (pool stays above 262,144). Parity gate on vs off in one session. 0 disables.
            export SGLANG_LM_HEAD_INT8_UNTIE="${SGLANG_LM_HEAD_INT8_UNTIE:-1}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --attention-backend triton ${_ENV_GEMMA_GRAPH:---cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled} --tool-call-parser gemma4 ${_ENV_GEMMA_TOPK:-} --swa-full-tokens-ratio 0.0625 --triton-attention-num-kv-splits ${GEMMA_KV_SPLITS:-64}"
            # [095] decode-time int4 MoE GEMV: 111.1 -> 151.3 tok/s at 262K, 148 -> 222 at 1K; gate at parity
            # (needle 15/15 vs 12/15, MMLU / HumanEval identical). 0 = Triton path.
            export SGLANG_MOE_GEMV_INT4="${SGLANG_MOE_GEMV_INT4:-1}"
            ;;
        gemma4-31b)
            # Gemma 4 31B Dense AWQ — in-house BF16->GPTQ->AWQ rebuild
            # (mattbucci/gemma-4-31B-AWQ). Multimodal: language model quantized
            # to INT4, vision_tower + embed_vision kept FP16 via
            # modules_to_not_convert (same layout as the working 26B AWQ). 5/5
            # capability PASS at 256K — basic + tool + thinking + content-aware
            # vision + video (2026-05-27). Replaces the AutoRound mirror, whose
            # vision hallucinated (text-only calibration).
            #
            # head_dim=256 forces the serving flags below: on 3090 sm_86,
            # FlashInfer rejects head_dim=256 (NUM_MMA_D_QK=32 invalid → first
            # prefill crashes "Unsupported max_mma_kv: 0"), so use
            # --attention-backend triton; triton in turn rejects FP8 E4M3 KV on
            # sm_86, so KV_DTYPE=auto (FP16); graphs ENABLED 2026-06-10 (sprint B1:
            # triton captures fine at bs=1 — the old head_dim concern was wrong).
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/gemma-4-31B-AWQ}"
            REASONING="--reasoning-parser gemma4"
            # Gemma 4 templates render thinking OFF unless enable_thinking is
            # true; no agentic scaffold sends it. Server default = thinking on
            # (per-request chat_template_kwargs still win: setdefault merge).
            THINK_DEFAULT="${THINK_DEFAULT:-{\"enable_thinking\": true}}"
            #  * patch 070 (2026-11-01): <= 16-token follow-up turns on a cached prefix run
            #    their full-attention layers through the split-KV kernel: 1-token turn
            #    274 -> 71 ms @140K, 437 -> 92 ms @233K at parity (MMLU 30/30, HE 30/30,
            #    needle 6/6; receipt benchmarks/quality/cache-hit-extend-2026-11-01.md).
            #    Cap 64 (chunked, 16-row chunks on the 512-wide global layers): agentic
            #    64-token turn at 197K 666 -> 270 ms with the tokenizer cache, needle 6/6.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS:-64}"
            # 2026-11-02: prefix-aware cap — once the cached prefix is >= 32K the route takes turns of
            # up to 128 new tokens (tool results); 128-token turn at 131K / 197K: gemma4-31b 273 -> 190 /
            # 382 -> 254 ms, flint 136 -> 105 / 194 -> 121 ms; 64/96-token turns and <32K unchanged;
            # needle outputs identical. 0 keeps the single cap.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP:-128}"
            # Decode KV tile (patch 083): the grouped decode kernel walks the global layers' KV 64 keys x 8 warps
            # (upstream 32 x 4 is compute-bound under the fp32 P.V dot). 35.6 -> 41.8 tok/s at 223K, 54.4 -> 55.4 at
            # 37K; caps 5/5, needle 6/6 at 131K + 240K, MMLU 54/57, HE 30/30. 0 = upstream tile.
            # Receipts benchmarks/profiling/decode-tile-083-2026-11-13/.
            export SGLANG_TRITON_DECODE_GROUPED_BLOCK_N="${SGLANG_TRITON_DECODE_GROUPED_BLOCK_N:-64}"
            export SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS="${SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS:-8}"
            # One-pass prefill route (patch 080): extends of >= 257 rows on the 512-wide global-attention
            # layers run flashinfer's paged prefill over the e5m2 pool (SWA layers stay on Triton). Cold TTFT
            # 17.8 -> 13.7 s at 32K, 146.5 -> 95.8 s at 131K, 477 -> 295 s at 250K, TPOT unchanged; two-pass
            # gate: MMLU 328 vs 326 of 342, HumanEval 312 vs 312 of 328, needle band 10/10 both arms, caps
            # 5/5. The first routed request per JIT cache pays a one-time flashinfer compile. 0 disables.
            export SGLANG_EXTEND_FLASHINFER_MIN_ROWS="${SGLANG_EXTEND_FLASHINFER_MIN_ROWS:-257}"
            # patch 084 (2026-11-13): INT8 copy of the tied output head — the bf16 head gemv
            # over the vocab shard was 13-17 % of the decode step. Costs the INT8 copy in VRAM
            # (pool stays above 262,144). Parity gate on vs off in one session. 0 disables.
            export SGLANG_LM_HEAD_INT8_UNTIE="${SGLANG_LM_HEAD_INT8_UNTIE:-1}"
            # Patch 089: block-parallel KV index gather, +0.7..1.1 % decode at 262K on the Gemma 4 triton
            # presets (indices identical; greedy needle cell-identical on vs off). 0 = serial.
            export SGLANG_KV_INDEX_TOKEN_BLOCKS="${SGLANG_KV_INDEX_TOKEN_BLOCKS-1}"
            #  * patch 071 (2026-11-01): W4A8 prefill on the dense AWQ-Marlin linears —
            #    fresh-prefill TTFT 169 -> 147 s @131K (-13 %; the 512-wide global-layer
            #    attention is the larger share here), decode identical, MMLU 55/57, HE 30/30,
            #    needle 3/3 (receipt benchmarks/fleet-w4a8-2026-11-01/). 0 disables.
            export SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS="${SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS:-2048}"
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"  # A5: e5m2 FP8 KV compiles on triton sm_86 (e4m3/fp8e4nv does not) -> 130K->260K pool, retrieval 1.0 to 258K true
            # BF16 — Gemma 4 SigLIP vision tower NaNs in FP16 (attention softmax
            # overflows past 65504). Override DTYPE=float16 only for text-only use.
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            CTX=262144; MEM=0.92; MAX_RUNNING=1; CHUNKED=4096  # MEM 0.92 + e5m2 FP8 KV (A4+A5): 24K->260K pool, 5/5 caps, tooluse 1.0@258K true
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            # 2026-05-31: ship R9700's gemma4_chat_template.jinja override (two fixes
            # vs the upstream embedded template: always close the model turn after
            # tool_call, and open a fresh model turn after tool_response). Without
            # these, opencode's title-gen pattern [assistant(tool_call), tool, user]
            # leaves the prior turn unclosed → runaway to max_tokens=8192 → empty diff.
            # Override with GEMMA4_31B_CHAT_TEMPLATE="--chat-template <file>".
            CHAT_TEMPLATE="${GEMMA4_31B_CHAT_TEMPLATE:---chat-template $SCRIPT_DIR/gemma4_chat_template.jinja}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --attention-backend triton ${_ENV_GEMMA_GRAPH:---cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled} --tool-call-parser gemma4 ${_ENV_GEMMA_TOPK:-} --swa-full-tokens-ratio 0.05 --triton-attention-num-kv-splits ${GEMMA_KV_SPLITS:-64}"
            # SPEC_DECODE default ON (SPEC_DECODE=0 opts out): Google's MTP assistant draft for this model
            # (google/gemma-4-31B-it-assistant, 0.94 GB bf16; 4 layers that attend over the target's own KV, so
            # no second KV pool — SGLang FROZEN_KV_MTP, reached through NEXTN). 5 draft steps / 6 verified
            # tokens is the draft's trained horizon (num_assistant_tokens 6). Natural-prompt greedy decode
            # 71.5 / 65.6 / 54.6 / 44.9 -> 176.7 / 174.4 / 118.5 / 80.2 tok/s at 1K / 32K / 131K / 256K; at the
            # default sampling temperature 70 -> 203-213 at 1K, 64 -> 146-166 at 33K. Gate spec vs plain in
            # one session: caps 5/5 both, MMLU 55 vs 54 of 57, HumanEval 30/30 both, needle 6/6 to 252K both,
            # 256K reasoning 100 % both, cache-hit turn TTFT unchanged. Needs patch 096 (no draft-row
            # reservation in the KV pool: 284K tokens at this fraction instead of 225K).
            # Receipts benchmarks/profiling/gemma4-31b-mtp-profile-2026-11-16/.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                GEMMA_DRAFT="${GEMMA_DRAFT:-$MODELS_DIR/drafts/gemma-4-31B-it-assistant}"
                [[ -f "$GEMMA_DRAFT/config.json" ]] || { echo "ERROR: gemma4-31b SPEC_DECODE: MTP assistant not found at $GEMMA_DRAFT (download google/gemma-4-31B-it-assistant there, or SPEC_DECODE=0)" >&2; exit 1; }
                EXTRA_ARGS="$EXTRA_ARGS \
                    --speculative-algorithm NEXTN \
                    --speculative-draft-model-path $GEMMA_DRAFT \
                    --speculative-draft-model-quantization unquant \
                    --speculative-num-steps ${GEMMA_MTP_STEPS:-5} --speculative-num-draft-tokens $(( ${GEMMA_MTP_STEPS:-5} + 1 )) --speculative-eagle-topk 1 \
                    --speculative-attention-mode decode"
                # Grouped verify (patch 081): one pass over each KV head serves its 8 query heads x 6 rows
                # (per-head verify: no gain past 100K). The 512-wide global layers take an 8-head x 64-key
                # tile at 1 pipeline stage (the table's 4 x 64 reads each KV head twice; 2+ stages overflow
                # shared memory): 1857 -> 1219 us per layer at 244K, spec cycle 45.9 -> 38.8 ms at 256K.
                export SGLANG_VERIFY_SHARED_KV_CUDA="${SGLANG_VERIFY_SHARED_KV_CUDA:-1}"
                export SGLANG_VERIFY_SHARED_KV_TILE="${SGLANG_VERIFY_SHARED_KV_TILE-8,64,8}"
                export SGLANG_VERIFY_SHARED_KV_MAX_SPLITS="${SGLANG_VERIFY_SHARED_KV_MAX_SPLITS-40}"
                # Patch 097: the draft's tied head (262144 x 1024 bf16) was read in full on both ranks at
                # every draft step; each rank now scores half the vocabulary and the ranks exchange the
                # argmax. Spec cycle 24.2 -> 22.4 ms at 32K, 30.6 -> 28.9 ms at 131K, same tokens. 0 = full head.
                export SGLANG_MTP_DRAFT_SPLIT_ARGMAX="${SGLANG_MTP_DRAFT_SPLIT_ARGMAX:-1}"
                # Patch 102: the draft's full-attention layer read the whole target KV on each of its 5 steps;
                # it now reads the 256 best-scoring 64-key pages (chosen once a cycle) plus the first page, the
                # last and the tail, and stays dense below 65,536 keys. Only the draft changes. Spec cycle
                # 37.4 -> 33.9 ms at 258K, 29.1 -> 27.4 at 131K, +0.5 % at 1K / 32K; acceptance unchanged,
                # needle 6/6 and the 256K reasoning probe 100 % on and off. 0 = dense read.
                export SGLANG_MTP_DRAFT_TOPK_PAGES="${SGLANG_MTP_DRAFT_TOPK_PAGES-256}"
            fi
            ;;
        gemma4-12b)
            # Gemma 4 12B unified omni (Gemma4UnifiedForConditionalGeneration) —
            # serving-side bringup (patch 043 grafts the upstream gemma4_unified
            # loader onto our v0.5.12 tree). Most KV-efficient Gemma: MQA on the 8
            # global layers (num_global_key_value_heads=1) + 5:1 sliding:full (48
            # layers, window 1024) + attention_k_eq_v → ~8 KB/token, so 256K fits
            # trivially. UNLIKE 26B/31B it has NO heavy SigLIP vision tower — raw
            # pixel/audio patches go straight into LM space via lightweight
            # embedders, so BF16 weights are only ~24 GB and fit 2x24GB at TP=2
            # WITHOUT quantization (this preset validates the loader at BF16; an
            # AWQ int4 build comes later on the separate calib device).
            #
            # head_dim=256 / global_head_dim=512 → same Ampere attn constraints as
            # 26B/31B: FlashInfer rejects head_dim>256, so --attention-backend
            # triton; triton rejects FP8 E4M3 KV on sm_86, so KV_DTYPE=auto (FP16);
            # graphs ENABLED 2026-06-10 (sprint B1: triton captures at bs=1).
            #
            # Serves the -it (instruction-tuned) checkpoint — the deployable one;
            # the base is a raw next-token model. gemma4_unified is a tx-5.10 arch:
            # patches 042/044/045/046 back-port the loader + config + full processor
            # stack (Processor/Image/Audio/Video) so our tx-5.6 env serves it without
            # a fleet-wide transformers bump. reasoning/tool parsers reuse gemma4
            # (chat_template ships in tokenizer_config.json). Override MODEL= for an
            # Defaults to the in-house int4 AWQ (RTN-from-QAT, /data/models/gemma-4-12B-it-AWQ):
            # weights 5.4 GB/rank vs 24 GB BF16, KV cap 102K vs 47K @TP=2, text 4096 quality
            # == BF16. Override MODEL=$MODELS_DIR/hf-google/gemma-4-12B-it for the BF16 -it.
            # Full omni: text + reasoning + tool-call + vision (patch 048 added the unified
            # processor's __call__ image-token expansion — answers "Red" to a red image).
            MODEL="${MODEL:-/data/models/gemma-4-12B-it-AWQ}"
            [ -d "$MODEL" ] || MODEL="$MODELS_DIR/hf-google/gemma-4-12B-it"
            REASONING="--reasoning-parser gemma4"
            # Gemma 4 templates render thinking OFF unless enable_thinking is
            # true; no agentic scaffold sends it. Server default = thinking on
            # (per-request chat_template_kwargs still win: setdefault merge).
            THINK_DEFAULT="${THINK_DEFAULT:-{\"enable_thinking\": true}}"
            # fp8_e5m2 KV + the 64 x 8 grouped decode tile (as on gemma4-31b): 74.2 -> 98.8 tok/s @262K,
            # pool 543K -> 1.09M tokens; gate at parity vs fp16 (task-first needle 10/25 both, MMLU 49 vs
            # 50 of 57, HumanEval 29/30 both, caps 5/5, 256K reasoning 44 % both;
            # benchmarks/quality/gemma4-12b-kv*). KV_DTYPE=auto restores fp16.
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"
            export SGLANG_TRITON_DECODE_GROUPED_BLOCK_N="${SGLANG_TRITON_DECODE_GROUPED_BLOCK_N:-64}"
            export SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS="${SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS:-8}"
            # AWQ weights are int4; BF16 only for the vision-tower numerics (n/a here, no tower).
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=4096
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            # One-pass prefill route (patch 080): extends of >= 257 rows on the 512-wide global-attention
            # layers run flashinfer's paged prefill over the bf16 pool (SWA layers stay on Triton). Cold TTFT
            # 9.8 -> 7.7 s at 32K, 81.8 -> 49.8 s at 131K, 265.3 -> 147.0 s at 250K, TPOT unchanged; two-pass
            # gate: MMLU 292 vs 291 of 342, HumanEval 302 vs 298 of 328, needle band 7/10 vs 6/10, caps
            # 5/5. The first routed request per JIT cache pays a one-time flashinfer compile. 0 disables.
            export SGLANG_EXTEND_FLASHINFER_MIN_ROWS="${SGLANG_EXTEND_FLASHINFER_MIN_ROWS:-257}"
            # patch 084 (2026-11-13): INT8 copy of the tied output head (see gemma4-31b). 0 disables.
            export SGLANG_LM_HEAD_INT8_UNTIE="${SGLANG_LM_HEAD_INT8_UNTIE:-1}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --attention-backend triton ${_ENV_GEMMA_GRAPH:---cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled} --tool-call-parser gemma4 ${_ENV_GEMMA_TOPK:-} --swa-full-tokens-ratio 0.0625 --triton-attention-num-kv-splits ${GEMMA_KV_SPLITS:-64}"
            ;;
        qwen3-vl-32b)
            # Qwen3-VL-32B-Instruct AWQ — 20 GB weights (11 shards). The prior
            # MEM=0.85 / MAX_RUNNING=16 / CTX=16384 defaults OOM cold at TP=1
            # on the KV-pool sizing step (post-weight-load: ~3 GB free, KV
            # pool wants 16 × 16384 × ~24 KB ≈ 6 GB). TP=1-viable defaults
            # below. For TP=2 once the second 3090 returns, override via env:
            # `CTX=150000 MEM=0.85 MAX_RUNNING=16 ./scripts/launch.sh qwen3-vl-32b`.
            #
            # 2026-05-06: repointed from community QuantTrio/Qwen3-VL-32B-
            # Instruct-AWQ-4bit to R9700's self-cal `mattbucci/Qwen3-VL-32B-
            # AWQ` (their task #58 ship, commit 62fa459). Self-calibrated
            # from Qwen/Qwen3-VL-32B-Instruct BF16 base via balanced_thinking_
            # vision recipe (27h GPTQ on CPU). Validated cleanly on Ampere
            # at TP=1 / 4K port 23370: 3/3 PASS validator (basic + vision
            # 'a solid red circle with a black outline centered on a white
            # background' + video 'a red circle moves from the left side of
            # the screen to the right side'); probe_vision STRONG; probe_
            # codegen STRONG 8/8. Per the build-from-scratch rule, R9700's
            # self-cal supersedes the community QuantTrio reference. Override
            # back to QuantTrio with MODEL=$MODELS_DIR/Qwen3-VL-32B-Instruct-
            # AWQ-4bit if you want to A/B against the community reference.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3-VL-32B-AWQ}"
            # 2026-05-31: CTX bumped 4K -> 131072 (model card max — 131K is
            # the architectural limit, not a memory wall), MEM 0.93 -> 0.85
            # (fleet default). Prior 4K + 0.93 defaults were TP=1-era cold-
            # launch safety; we're long-since back on TP=2. AWQ-int4 weights
            # are 10 GB/card at TP=2; KV @ 131K × ~24 KB/tok = ~3 GB → comfortable.
            CTX="${_ENV_CTX:-131072}"
            MEM="${_ENV_MEM:-0.85}"
            MAX_RUNNING="${_ENV_MAX_RUNNING:-1}"
            CHUNKED="${_ENV_CHUNKED:-4096}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen"
            ;;
        qwen36-vl-reap)
            # Qwen3.6-VL-REAP-26B-A3B-AWQ — Qwen3.6 VL (vision-language) with
            # Cerebras REAP prune to ~26B params (192 experts). Native AWQ.
            # Standard Qwen3-VL multimodal serving path; --enable-multimodal
            # required for image inputs.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.6-VL-REAP-26B-A3B-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.85; MAX_RUNNING=4; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-32}"
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --tool-call-parser qwen3_coder"
            # CUDA graphs ON (the qwen36 capture config) + fp8_e4m3 KV. The disabled-graph pin was
            # bring-up baggage: 23.1 -> 186.6 tok/s @262K (graphs alone 148.6), pool 1.21M -> 2.42M
            # tokens. Gate fp16-graph vs fp8-graph at parity: task-first natural-haystack needle
            # 25/25 both, MMLU 42 vs 41 of 57, HumanEval 30/30 both, 256K reasoning 100 % both.
            # Vision is broken on this checkpoint in every arm (third-party base dropped the vision
            # tensors). KV_DTYPE=auto restores fp16.
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e4m3}"
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill ${PREFILL_GRAPH_MAX_SEQ:-262144}"
            ;;
        qwen36-dense|qwen36-27b)
            # patch 071 (2026-11-01): W4A8 prefill, same path as qwen38 (dense 27B GDN hybrid):
            # fresh-prefill TTFT 71.6 -> 50.8 s @131K (-29 %), decode identical, MMLU 55/57 (ref 54),
            # HE 30/30, needle 3/3 (receipt benchmarks/fleet-w4a8-2026-11-01/). 0 disables.
            export SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS="${SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS:-2048}"
            # Qwen3.6-27B Dense AWQ. Canonical preset name is qwen36-dense
            # (alias: qwen36-27b). The earlier `qwen35` alias was removed
            # because it served a Qwen3.6-family model — misleading.
            # Qwen3.5 and Qwen3.6 are distinct generations: each has its own
            # dense and MoE variants. The Qwen3.5-27B Dense AWQ is available
            # at $MODELS_DIR/hf-mattbucci/Qwen3.5-27B-AWQ-4bit-calibrated;
            # add a separate `qwen35-dense` preset if it ever ships.
            #
            # Repointed 2026-05-01 (second time): now defaults to
            # mattbucci/Qwen3.6-27B-AWQ (R9700's `balanced_thinking_text` recal
            # 2026-05-01, 3/3 PASS basic+thinking+vision on Ampere TP=1 / 4K).
            # Prior default was mattbucci/Qwen3.5-27B-AWQ (Apr-29) which only
            # passed basic+thinking — vision regressed on the validator-patch.
            # Override with `MODEL=$MODELS_DIR/hf-mattbucci/Qwen3.5-27B-AWQ-4bit-calibrated`
            # if you want the older Qwen3.5 family for A/B testing.
            #
            # Cross-team breadcrumb (R9700 commit 6de2ff9, 2026-05-08): R9700
            # found DECODE_STEPS=32 + per-Linear AWQ + DeltaNet + thinking-mode
            # crashes the scheduler on RDNA4. They reduced their qwen36-27b
            # to =8 (matching qwen36-moe). Ampere may tolerate =32 (different
            # kernel selection); leaving =32 here for now since all 3090 TP=2
            # validation has been at MAX_RUNNING=8 multi-user where higher
            # decode-steps amortize launch overhead. If thinking-mode regresses
            # on Ampere TP=2 once 2nd 3090 returns, try DECODE_STEPS=8.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.6-27B-AWQ}"
            # 2026-05-31: CTX bumped 32K -> 262144 (model card native max),
            # MEM 0.80 -> 0.85 (matches fleet default; DeltaNet replication
            # adds ~3 GB but AWQ-int4 weights are 13.5 GB so headroom is fine
            # at TP=2). Prior 32K was stale TP=1-era conservative.
            CTX=262144; MEM=0.85; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-24}"
            CHAT_TEMPLATE="--chat-template \$MODEL/chat_template.jinja"
            REASONING="--reasoning-parser qwen3"
            # 2026-11-02: prefill CUDA graph (breakable, bs-1 captures for 8-128-token
            # extends) — the flashinfer extend of a cache-hit follow-up turn was launch-bound.
            # Agentic 1-token turn 84 / 91 / 90 -> (32K first-request warm-up) / 44 / 48 ms at
            # 32K / 131K / 197K, 64-token 82 / 97 / 102 -> 43 / 87 / 102 ms; MMLU 55/57,
            # HE 30/30, needle 3/3, caps 5/5 (benchmarks/profiling/multiturn-cache-2026-11-01/).
            # The bucket list is the token-count capture list — without it the capture silently disables.
            CUDA_GRAPH="--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill ${PREFILL_GRAPH_MAX_SEQ:-262144}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            # MTP draft default ON (SPEC_DECODE=0 opts out): the checkpoint's own multi-token-prediction head, which the
            # AWQ conversion dropped, extracted from the original repo (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-27B;
            # after the M4 rig's finding). An EAGLE-style draft: one full-attention block, the target's embedding and
            # LM head shared, a one-layer KV pool of its own. Natural-text decode 86 / 80 / 69 / 58 -> 157 / 144 / 101 / 85
            # tok/s at 1K / 32K / 131K / 250K (3 steps; 2 and 1 lose); pool 449K tokens (661K plain), cold TTFT +5 %; MMLU 55/57 both.
            # Gate draft vs plain in one session: caps 5/5 both, HumanEval 30/30 both, needle 6/6 to 229K, 256K
            # reasoning 9/9. Receipts benchmarks/qwen-mtp-2026-11-30/. Without the draft directory the preset serves plain.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                QWEN_MTP="${QWEN_MTP:-$MODELS_DIR/drafts/Qwen3.6-27B-mtp}"
                if [[ -f "$QWEN_MTP/config.json" ]]; then
                    EXTRA_ARGS="$EXTRA_ARGS \
                        --speculative-algorithm NEXTN \
                        --speculative-draft-model-path $QWEN_MTP \
                        --speculative-draft-model-quantization unquant \
                        --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
                        --speculative-attention-mode decode"
                else
                    echo "NOTE: qwen36-dense: no MTP draft at $QWEN_MTP, serving without one (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-27B)" >&2
                fi
            fi
            ;;
        qwen36-dense-ct)
            # CT-format variant of qwen36-dense (Qwen3.6-27B Dense, compressed-
            # tensors quant instead of native AWQ). Same Qwen3.6 base, different
            # layout — useful for A/B against the AWQ variant since some
            # patches behave differently across quant formats.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.6-27B-AWQ-CT}"
            QUANT="compressed-tensors"
            CTX=32768; MEM=0.80; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-24}"
            CHAT_TEMPLATE="--chat-template \$MODEL/chat_template.jinja"
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            ;;
        qwopus38|qwopus38-27b)
            # Jackrong/Qwopus3.8-27B-Coder-Flash (coding / agentic SFT of Qwen3.8-27B, same
            # architecture) — in-house GPTQ -> AWQ ship, same recipe as qwen38; everything below
            # is the qwen38 block (fallthrough), only the checkpoint and the served name differ.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwopus3.8-27B-Coder-Flash-AWQ}"
            ;&
        qwen38|qwen38-27b)
            # patch 071 (2026-11-01): prefill calls with >= 2048 rows run per-token INT8
            # activations x a per-channel INT8 copy of the Marlin INT4 weight through the
            # unlocked GA102 INT8 tensor path (CUTLASS int8_scaled_mm); decode stays W4A16.
            # Fresh-prefill TTFT 13.4 -> 8.6 s @32K, 71.4 -> 51.0 s @131K, 185.6 -> 144.9 s
            # @262K, decode identical, MMLU 30/30 HE 29/30 needle 6/6 (receipt
            # benchmarks/qwen38/w4a8-prefill-2026-11-01/). 0 disables.
            export SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS="${SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS:-2048}"
            # Qwen3.8-27B Dense hybrid VL (released 2026-08-14). Declares
            # Qwen3_5ForConditionalGeneration / model_type qwen3_5 — a
            # Qwen3.5-FAMILY model, so the existing patch set applies as-is
            # (002/031 DeltaNet AWQ loaders, 003/007 GDN kernels, 056 conv
            # state, 018 vision dict-wrap, 035 config fallbacks). Shape is a
            # near-twin of qwen36-dense (64 layers, head_dim 256, 4 KV heads),
            # which is this preset's donor — but Qwen3.8 adds native VIDEO
            # (hour-scale) and in-checkpoint MTP.
            #
            # 48 of 64 layers are Gated DeltaNet, so only 16 layers hold a KV
            # pool: ~64 KB/token, ~8 GB/card at 256K with TP=2 — 262144 is
            # comfortable. Untied embeddings at vocab 248320 make the INT4
            # ship ~19 GB (embed + lm_head stay BF16), not the ~15 GB a 27B
            # suggests; MEM starts at qwen36-dense's 0.85.
            #
            # MTP weights ship in the checkpoint but the MAIN loader skips
            # every "mtp" name — they are inert here. Speculative decoding via
            # Qwen3_5ForCausalLMMTP is an untried future lever (would need the
            # MTP layers quantized to match, which our recipe deliberately
            # leaves BF16).
            # MAX_RUNNING=1 is LOAD-BEARING here, unlike the qwen36-dense donor
            # (which uses 8). Measured 2026-08-18 on the self-calibrated ship:
            #   MAX_RUNNING=8/6 -> max_total_num_tokens =  32,516  (context
            #                      claim of 262144 is a LIE; deep requests fail)
            #   MAX_RUNNING=1   -> max_total_num_tokens = 697,368  (2.7x the
            #                      262144 context — full depth with headroom)
            # Two reasons this model is tighter than the 3.6 donor: the ship is
            # ~18 GB (untied embeddings, 248,320 vocab, and lm_head stays BF16)
            # vs ~15 GB, and 48 of 64 layers carry DeltaNet recurrent state that
            # is replicated per concurrent slot. Multi-user is still possible —
            # but drop --context-length to ~32K when raising --max-running, and
            # re-read max_total_num_tokens from /get_server_info rather than
            # trusting the context flag.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.8-27B-AWQ}"
            QUANT="${QUANT:-awq_marlin}"
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=8192; DECODE_STEPS=32
            # Recurrent-state cache (issue #42): at 8 slots a long prompt takes most of them, and a repeat
            # after 4 interleaved 11K-token prompts re-prefilled from zero (0 of 4 hits; 0 of 10 at 1.6K). 32
            # slots hit 10 of 10 at both sizes for ~4.4K tokens of KV pool a slot (448,977 -> 342,858, still
            # above the window); decode unchanged. MAMBA_CACHE_SIZE overrides. qwen36 / qwen36-ream use 32 too
            # (pools 1.01M / 1.45M); qwen36-dense 24 (a slot costs 7.7K there: 325K left; 32 leaves 254K, under the window).
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-32}"
            REASONING="--reasoning-parser qwen3"
            # prefill CUDA graph (2026-11-01): bs-1 captures for 8/16/32/64/128-token prefills, so a
            # cache-hit follow-up turn replays a graph instead of an eager 64-layer launch (the
            # 120 ms idle gap in the extend profile). Agentic 1-token turn 79 / 88 / 92 -> 39 / 72 ms
            # at 32K / 197K; MMLU 53/57, HE 29/30, needle 6/6, caps 5/5; capture costs 0.14 GB.
            # `full` crashes at capture (IndexError) and the bucket list is the token-count list —
            # without it the capture silently disables. Receipt benchmarks/profiling/multiturn-cache-2026-11-01/.
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill ${PREFILL_GRAPH_MAX_SEQ:-262144}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            # SPEC_DECODE opt-in: DSpark speculative decoding with RedHatAI's
            # Qwen3.8-27B-speculator.dspark (gamma 8, 5-layer sliding-window
            # draft; vLLM speculators config flattened to the SGLang layout by
            # scripts/specforge/flatten_dspark_speculators_config.py, linked at
            # drafts/qwen38-dspark). Validated on CUDA 2026-09-27 (same-server
            # A/B, greedy): 1.54x / 1.47x / 1.39x decode at 60-tok / 34K / 49K
            # dense prose, 2.79x on predictable text — R9700's Triton 0.24x
            # at-depth cliff does NOT reproduce on sm_86 (receipt
            # benchmarks/quality/dspark-cuda-depth-ab-2026-09-27.md).
            # Needs patch 099 (DSparkWorkerV2 pp_proxy_tensors kwarg).
            # BF16 target: the draft ships BF16 and the aux hidden states it
            # reads from the target must match (same rule as the qwen36
            # DFlash opt-in). --speculative-num-draft-tokens must equal
            # block_size + 1 (= 9; boot rejects anything else);
            # --disable-overlap-schedule + the mamba extra_buffer radix
            # strategy are the spec-family boot requirements on DeltaNet
            # hybrids. The window stays at the preset's true 256K: with the
            # preset's fp8_e4m3 KV the pool is 307,659 tokens at
            # --context-length 262144 (draft weights cost 2.38 GB/card;
            # verified at 250,550 actual tokens, 58.5 vs 48.4 tok/s no-spec).
            # A bf16-KV DSpark server only reaches 153K — do not "fix" the
            # window down to 128K, fix the KV dtype. SPEC_CTX overrides.
            # Default draft since 2026-11-30: the checkpoint's own MTP head (scripts/specforge/extract_qwen_mtp.py
            # Qwen/Qwen3.8-27B; the base model's head also serves the Qwopus fine-tune). Natural-text decode at 1K /
            # 32K / 131K / 250K: plain 86 / 81 / 69 / 58, MTP head 167 / 118 / 99 / 80 (qwopus38 171 / 112 / 102 / 78),
            # DSpark 147 / 126 / 82 / 83. The head's cycle is cheaper at every depth (19.7-33.2 against 24.6-33.7 ms: it
            # verifies 4 tokens, DSpark 9), its pool is 449K tokens against DSpark's 321K, and it needs no bf16 target.
            # Gate head vs plain in one session: caps 5/5 both, HumanEval 29/30 both (qwopus 30/30 both), MMLU 54/54
            # (qwopus 52/51), needle 6/6 to 229K, 256K reasoning 9/9. Receipts benchmarks/qwen-mtp-2026-11-30/.
            # SPEC_DECODE=0 serves plain, SPEC_DECODE=dspark the DSpark draft above; without the head's directory the
            # preset serves plain.
            # QWEN38_LOOP=T (2..4, opt-in, issue #43): looped Qwen3.8 -- jasontitus/loopedqwen v3.1 (MIT), port of
            # R9700 patch 154 as patch 105 (models/qwen3_5_loop.py). Layers 24..39 run T times; the extra passes are
            # extra layer ids with their own KV / GDN state, weights shared with the stock core, rank-16 LoRA as an
            # additive side path beside the Marlin linears. Text only, no draft with it. QWEN38_LOOP_CD=w adds
            # LoopCD-Hidden (the reference uses 0.15 at T=3).
            if [[ -n "${QWEN38_LOOP:-}" && "${QWEN38_LOOP}" != "1" ]]; then
                export SGLANG_QWEN38_LOOP_PASSES="$QWEN38_LOOP"
                export SGLANG_QWEN38_LOOP_CKPT="${QWEN38_LOOP_CKPT:-$MODELS_DIR/loops/loopedqwen-qwen38/v3.1/ckpt_200.safetensors}"
                [[ -f "$SGLANG_QWEN38_LOOP_CKPT" ]] || { echo "ERROR: qwen38 QWEN38_LOOP: no adapter at $SGLANG_QWEN38_LOOP_CKPT" >&2; exit 1; }
                export SGLANG_QWEN38_LOOP_VERIFY="${SGLANG_QWEN38_LOOP_VERIFY:-$MODEL}"
                [[ -n "${QWEN38_LOOP_CD:-}" ]] && export SGLANG_QWEN38_LOOP_CD="$QWEN38_LOOP_CD"
                SPEC_DECODE=0
            fi
            case "${SPEC_DECODE:-1}" in
                0) ;;
                dspark)
                    DSPARK_DRAFT="${DSPARK_DRAFT:-$MODELS_DIR/drafts/qwen38-dspark}"
                    [[ -f "$DSPARK_DRAFT/config.json" ]] || { echo "ERROR: qwen38 SPEC_DECODE: DSpark draft not found at $DSPARK_DRAFT (run scripts/specforge/flatten_dspark_speculators_config.py)" >&2; exit 1; }
                    CTX="${SPEC_CTX:-262144}"
                    DTYPE="bfloat16"
                    EXTRA_ARGS="$EXTRA_ARGS \
                        --speculative-algorithm DSPARK \
                        --speculative-draft-model-path $DSPARK_DRAFT \
                        --speculative-draft-model-quantization unquant \
                        --speculative-num-draft-tokens 9 \
                        --speculative-attention-mode decode \
                        --disable-overlap-schedule \
                        --mamba-radix-cache-strategy extra_buffer"
                    ;;
                *)
                    QWEN_MTP="${QWEN_MTP:-$MODELS_DIR/drafts/Qwen3.8-27B-mtp}"
                    if [[ -f "$QWEN_MTP/config.json" ]]; then
                        EXTRA_ARGS="$EXTRA_ARGS \
                            --speculative-algorithm NEXTN \
                            --speculative-draft-model-path $QWEN_MTP \
                            --speculative-draft-model-quantization unquant \
                            --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
                            --speculative-attention-mode decode"
                    else
                        echo "NOTE: $PRESET: no MTP draft at $QWEN_MTP, serving without one (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.8-27B)" >&2
                    fi
                    ;;
            esac
            ;;
        inkling2-mini)
            # thinkingmachines/Inkling-2-Mini (Inkling2LoopForConditionalGeneration, 2026-11):
            # 26.4B / 3.4B-active MoE (128 experts top-8), layers 6-17 looped x3, 20 SWA(1024) +
            # 4 global layers with a compact relative bias + per-token sinks, text + image.
            # Shipped checkpoint only: NVFP4 / MXFP8 experts (ModelOpt), BF16 elsewhere.
            # Runs on UPSTREAM MAIN 884b0b9 (Inkling native, Hopper/Blackwell only) with our Ampere
            # port patches/inkling2-main/001-007 -- worktree /home/letsrtfm/sglang-main-1129, env
            # sglang-main-1129 (rollback: INKLING_ENV=sglang-main, the PR-51926 tree); the v0.5.23
            # production tree has no Inkling 2 (issue #32).
            #  * triton attention: the port's rel-bias Triton kernels replace FA4; Triton norm / clip /
            #    attention-residual kernels replace the CuTe-DSL ones (6,489 -> 1,497 kernels a step with the fused prologue).
            #  * decode CUDA graphs (118 -> 85 tok/s 1K -> 250K; global layers read a whole prefix in 128-key tiles x 96 splits); full prefill graphs for <=256-token
            #    extends (patch 003): follow-up first token 194 -> 84 ms @10K, 209 -> 116 ms @63K.
            #  * --enable-multimodal: upstream leaves Inkling 2 text-only by default.
            ENV_NAME="${INKLING_ENV:-sglang-main-1129}"
            MODEL="${MODEL:-$MODELS_DIR/hf-3rdparty/Inkling-2-Mini}"
            QUANT=""
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            # fp8 e5m2 KV (user decision 2026-11-29; KV_DTYPE=auto restores bf16): the 8 global-layer visits read the
            # whole prefix every step, so halving the KV bytes is the depth lever -- plain 84.8 against 75.0 tok/s at
            # 250K, pool 547K against 273K tokens with the draft; cold prefill 81 s at 250K (bf16 78 s) with the long-extend
            # tile and int32 slot tables. One 229K
            # needle cell (depth 0.1) deliberates past 512 tokens before answering (finds it at 2,048).
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"
            CTX="${_ENV_CTX:-262144}"; MEM="${_ENV_MEM:-0.80}"; MAX_RUNNING=1; CHUNKED="${_ENV_CHUNKED:-4096}"
            WATCHDOG=1800
            REASONING="--reasoning-parser inkling"
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64 128 256 --cuda-graph-max-bs-prefill 1"
            EXTRA_ARGS="${EXTRA_ARGS:-} --attention-backend triton --tool-call-parser inkling2 --enable-multimodal"
            # INKLING_TEAM=<slots>, DEFAULT 32 (user decision 2026-12-04, the production shape): the agent-team
            # setting (many omp subagents at once, R9700's fan-out guide). INKLING_TEAM=0 restores the one-slot
            # single-session preset (KV pool 547K instead of ~370K / ~334K with LoopCD). fp8 e5m2 KV doubles the shared pool (369K against 185K tokens at
            # 32 slots; bf16 ran at 0.95 of its pool and lost a module), decode graphs to the slot count, window
            # ratio 0.25, thinking stripped from the cache, no-draft tier from 24 requests. Fan-out eval 24/24 in
            # 429 / 451 s at 390-397 output tok/s (benchmarks/quality/fanout-inkling2-3090-s32-*.json).
            # Prefill graphs at team size (issue #37, benchmarks/inkling2/multi-slot-prefill-graphs-2026-12-02/):
            #   INKLING_TEAM_PREFILL_GRAPH=1 (default)  the one-slot preset's graphs with ONE request slot
            #       (full_prefill_max_req 1): a prefill batch of one request and <= 256 tokens replays a graph, any
            #       other batch runs eager. Follow-up first token 107 -> 43 ms (+1 token at 10K), 210 -> 153 ms
            #       beside 15 decoding requests; 0.48 GB a rank, KV pool unchanged, throughput unchanged.
            #   INKLING_TEAM_PREFILL_GRAPH=0  off (the setting before issue #37).
            #   INKLING_TEAM_PREFILL_GRAPH=N (2..8)  N request slots with device-built block tables
            #       (SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1): also covers several requests in one batch of
            #       <= 256 tokens (4 follow-ups at once 145 -> 119 ms); opt-in.
            if [[ "${INKLING_TEAM:-32}" != "0" ]]; then
                INKLING_TEAM="${INKLING_TEAM:-32}"
                MAX_RUNNING="$INKLING_TEAM"; INKLING_ADAPTIVE="${INKLING_ADAPTIVE:-1}"
                INK_PG="--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64 128 256 --cuda-graph-max-bs-prefill 1 --cuda-graph-config"
                case "${INKLING_TEAM_PREFILL_GRAPH:-1}" in
                    0) INK_PG="--cuda-graph-backend-prefill disabled" ;;
                    1) INK_PG="$INK_PG {\"prefill\":{\"full_prefill_max_req\":1}}" ;;
                    *) export SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1
                       INK_PG="$INK_PG {\"prefill\":{\"full_prefill_max_req\":$INKLING_TEAM_PREFILL_GRAPH}}" ;;
                esac
                CUDA_GRAPH="--cuda-graph-max-bs-decode $INKLING_TEAM $INK_PG"
                EXTRA_ARGS="$EXTRA_ARGS --swa-full-tokens-ratio 0.25 --strip-thinking-cache"
            fi
            # SPEC_DECODE default ON (SPEC_DECODE=0 opts out): DSpark with intuit/Inkling-2-Mini-dspark (rev 826a1be,
            # 606 MB bf16, Apache-2.0), a retrained draft of the bundled mtp.safetensors' architecture (mean accept
            # 3.43 vs 2.82 here). Patch 004 runs the draft on the Triton backend; its block attention and the
            # target verify go through the split-KV kernel (patch 001). Natural-prompt decode 118.1 / 112.4 / 98.0 /
            # 84.8 -> 314.8 / 162.5 / 122.0 / 112.1 tok/s at 1K / 32K / 131K / 250K. The draft's pool costs ~80K
            # tokens: MEM 0.82 keeps the 262K window. A cold inductor cache compiles the sampled-acceptance path on
            # the first sampled request (~2 min, then cached). Receipts benchmarks/inkling2/upstream-main-2026-11-29/.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                INK_DRAFT="${INK_DRAFT:-$MODELS_DIR/hf-3rdparty/Inkling-2-Mini-dspark-intuit}"
                [[ -f "$INK_DRAFT/mtp.safetensors" ]] || { echo "ERROR: inkling2-mini SPEC_DECODE: DSpark draft not found at $INK_DRAFT (download intuit/Inkling-2-Mini-dspark there, or SPEC_DECODE=0)" >&2; exit 1; }
                MEM="${_ENV_MEM:-0.82}"
                EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm DSPARK --speculative-draft-model-path $INK_DRAFT"
                # Patch 005 (R9700 146) no-draft tier, for multi-slot serving (MAX_RUNNING 1 never reaches it):
                # INKLING_ADAPTIVE=1 verifies the bonus token only from 24 requests (the GA102 boundary; DSpark beats
                # plain through 12); any other value passes through as the adaptive config (JSON or a path).
                case "${INKLING_ADAPTIVE:-0}" in
                    0) ;;
                    1) export SGLANG_RDNA4_DSPARK_ADAPTIVE='{"1":{"candidate_steps":[7]},"24":{"candidate_steps":[0]}}' ;;
                    *) export SGLANG_RDNA4_DSPARK_ADAPTIVE="$INKLING_ADAPTIVE" ;;
                esac
            fi
            # LoopCD (patch inkling2-main/008, R9700's production setting), DEFAULT ON (user decision 2026-12-04):
            # logit mode, strength 0.5, thinking rows guided. R9700: 57 vs 60 of 96 paired SWE-bench Lite (n.s.) in
            # 0.66x the session time. Here: ~10 % of the KV pool (369K -> 334K at 32 slots), ~15 % decode; on the
            # 16,638 single-right-token rows a wash except code (-0.65 pt). INKLING_LOOPCD=0 serves stock logits.
            # Hidden mode (free) or lazy mode exclude thinking rows, as R9700 does.
            export SGLANG_RDNA4_INKLING_LOOPCD="${INKLING_LOOPCD:-${SGLANG_RDNA4_INKLING_LOOPCD:-1}}"
            if [[ "${SGLANG_RDNA4_INKLING_LOOPCD_LAZY:-0}" == "1" || "${SGLANG_RDNA4_INKLING_LOOPCD_MODE:-logits}" == "hidden" ]]; then _lcd_guide=0; else _lcd_guide=1; fi
            export SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING="${INKLING_LOOPCD_GUIDE_THINKING:-${SGLANG_RDNA4_INKLING_LOOPCD_GUIDE_THINKING:-$_lcd_guide}}"
            ;;
        qwen4)
            # Qwen/Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration = the qwen4_exp architecture, 2026-12-03):
            # 35B / 3B-active MoE (256 experts, 8 routed + 1 shared), 10 x (3 Gated DeltaNet + 1 Qwen Sparse
            # Attention) layers, 4-branch hyper-connections, a 20B n-gram (PLE) table at layer 2, a 1-layer
            # MTP head, VL + video, 1M native context. Serves from the fleet tree since the v1.0.1 flip (issue
            # #60): v1.0.1 has the qwen4_moe alias and the qwen4 parsers, patches 019 / 020 carry the sm_8x
            # enablement and the INT8 linears. QWEN4_ENV=sglang-qwen4 runs the old PR 55182 worktree instead.
            # Checkpoint Nicolassuez/Qwen4-35B-A3B-W4A16: routed experts INT4 g32 (data-free RTN), Qwen's
            # FP8 n-gram table, BF16 elsewhere; the table (20.5 GB) stays in pinned host RAM.
            ENV_NAME="${QWEN4_ENV:-$ENV_NAME}"
            # Upstream's in-place split-K sparse decode on sm_8x (reads the selected rows from the KV pool, no
            # gather + pack): 3 % less verify-cycle time than our packed split-K at every depth to 262K; 0 = packed.
            export SGLANG_QSA_SPLITK_INPLACE="${SGLANG_QSA_SPLITK_INPLACE:-1}"
            # The QSA indexer's TileLang kernels auto-detect their target with the HIP detector FIRST, which
            # answers "hip" whenever /opt/rocm exists (it does here) even under a CUDA torch: the decode-graph
            # capture then dies compiling an MFMA kernel ("N must be divisible by 16, but got 8"). Pin CUDA;
            # nvcc for the JIT comes from CUDA_HOME, and its -ccbin from CXX: nvcc 13.2 cannot parse the host's
            # GCC 16 <functional> under -std=c++20 (TileLang's flag), GCC 15 is fine.
            export TILELANG_DEFAULT_TARGET="${TILELANG_DEFAULT_TARGET:-cuda}"
            export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
            [[ -x /usr/bin/g++-15 ]] && export CXX="${QWEN4_CXX:-/usr/bin/g++-15}"
            # The community build was made before Qwen replaced the release's MTP head (e45bb952, Dec 7) and
            # carries the first one. The -mtp1207 directory is the same build with the Dec 7 head swapped in
            # (scripts/quantize/swap_qwen4_mtp_head.py; packing reproduced bit for bit on the first head):
            # 2.56 -> 2.88 tokens per forward and +13 % decode on natural text, pooled over nine depths
            # (benchmarks/qwen4-35b-a3b/mtp-head-2026-12-17, issue #53). Falls back to the stock build.
            if [[ -z "${MODEL:-}" && -f "$MODELS_DIR/Qwen4-35B-A3B-W4A16-mtp1207/config.json" ]]; then
                MODEL="$MODELS_DIR/Qwen4-35B-A3B-W4A16-mtp1207"
            fi
            MODEL="${MODEL:-$MODELS_DIR/Qwen4-35B-A3B-W4A16}"
            QUANT=""
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            KV_DTYPE="${_ENV_KV_DTYPE:-auto}"
            CTX="${_ENV_CTX:-262144}"; MEM="${_ENV_MEM:-0.85}"; MAX_RUNNING=1; CHUNKED="${_ENV_CHUNKED:-8192}"
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-8}"
            REASONING="--reasoning-parser qwen4"
            # Prefill graphs for small extends (QWEN4_PREFILL_GRAPH=0 off): a cache-hit turn of 1 / 16 new tokens is
            # 106 / 170 -> 56 / 121 ms at 236K. The max-seq-len flag is a replay admission limit on the TOTAL
            # sequence length (v1.0.x): at the 128 the other presets carried, every turn past 128 tokens ran eager.
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1"
            [[ "${QWEN4_PREFILL_GRAPH:-1}" != "0" ]] && CUDA_GRAPH="$CUDA_GRAPH --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 256 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill ${PREFILL_GRAPH_MAX_SEQ:-262144}"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen4 --ple-offload-embedding"
            # QWEN4_LOOP=T (2..8, opt-in, issue #45): sliderforthewin/Looped-Qwen4-35B-A3B -- the core L12..27 runs T
            # times through the open-channel loop adapter (patches/qwen4/003, models/qwen4_loop.py; extra passes are
            # extra layer ids with their own KV / QSA / GDN state, weights shared). No draft with it (untested upstream).
            if [[ -n "${QWEN4_LOOP:-}" && "${QWEN4_LOOP}" != "1" ]]; then
                export SGLANG_QWEN4_LOOP_PASSES="$QWEN4_LOOP"
                export SGLANG_QWEN4_LOOP_CKPT="${QWEN4_LOOP_CKPT:-$MODELS_DIR/loops/Looped-Qwen4-35B-A3B/ckpt_best.safetensors}"
                [[ -f "$SGLANG_QWEN4_LOOP_CKPT" ]] || { echo "ERROR: qwen4 QWEN4_LOOP: no adapter at $SGLANG_QWEN4_LOOP_CKPT" >&2; exit 1; }
                SPEC_DECODE=0
            fi
            # SPEC_DECODE, DEFAULT mtp (SPEC_DECODE=0 off): the checkpoint's own 1-layer MTP head (NEXTN, 3 steps /
            # 4 tokens, Qwen's recipe). Natural-text decode 128 / 117 / 117 / 117 -> 241 / 164 / 161 / 158 tok/s at
            # 1K / 32K / 131K / 258K (accept ~2.2 at depth), caps 5/5, MMLU 28/30 (= plain), HumanEval 24/25 (plain
            # 25/25), needle 6/6; KV pool 601K -> 423K tokens. With patch qwen4/004 (split-K packed sparse decode,
            # cycle -8..-12 %): plain 135 / 133 / 132 / 131, MTP 234 / 151 / 185 / 180 tok/s. dflash = RadixArk/Qwen4-35B-A3B-Dflash2 (5 layers,
            # 2048-token window, block 8): the same acceptance and 153 tok/s at 258K, so it stays opt-in.
            # Receipts benchmarks/qwen4-35b-a3b/results-natural-{plain,mtp,dflash}.json (issue #45).
            case "${SPEC_DECODE:-mtp}" in
                0) ;;
                mtp|1)
                    EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NEXTN \
                        --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4" ;;
                dflash)
                    QWEN4_DRAFT="${QWEN4_DRAFT:-$MODELS_DIR/drafts/Qwen4-35B-A3B-Dflash2}"
                    [[ -f "$QWEN4_DRAFT/config.json" ]] || { echo "ERROR: qwen4 SPEC_DECODE=dflash: no draft at $QWEN4_DRAFT" >&2; exit 1; }
                    EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm DFLASH --speculative-draft-model-path $QWEN4_DRAFT \
                        --speculative-draft-model-quantization unquant --speculative-dflash-block-size ${QWEN4_DFLASH_BLOCK:-8}" ;;
                *) echo "ERROR: qwen4 SPEC_DECODE must be 0, mtp or dflash" >&2; exit 1 ;;
            esac
            # Load-time INT8 for the BF16 linears (patch 020, DEFAULT ON, QWEN4_INT8=0 off): the community
            # checkpoint quantizes only the experts, so a decode step was ~2.4 GB a rank of BF16 reads (GDN and
            # attention projections, hyper-connection mix weights, lm_head). They are repacked to Marlin W8A16
            # (group 128) after loading and the HC mix kernel reads int8 rows. Same session, as shipped: plain 135 /
            # 134 / 133 -> 158 / 156 / 155 tok/s at 1K / 32K / 262K, MTP 237 / 185 / 186 -> 283 / 209 / 199 (natural
            # text), KV pool 423K -> 548K tokens; caps 5/5 both arms, MMLU-57 52 -> 53, HumanEval-30 29 -> 30, needle
            # 9/9 to 250K. Off with the looped adapter and the DFlash draft (untested there; DFlash reads a dense head).
            if [[ "${QWEN4_INT8:-1}" != "0" && "${SPEC_DECODE:-mtp}" != "dflash" && -z "${SGLANG_QWEN4_LOOP_PASSES:-}" ]]; then
                export SGLANG_QWEN4_INT8_LINEARS="${SGLANG_QWEN4_INT8_LINEARS:-gdn,attn,head}"
                export SGLANG_QWEN4_INT8_GROUP="${SGLANG_QWEN4_INT8_GROUP:-128}"
                export SGLANG_QWEN4_INT8_HC="${SGLANG_QWEN4_INT8_HC:-1}"
                # Wide prefill calls (>= this many rows) go back to the dense BF16 weight, kept beside the packed
                # one: cold TTFT -6.6 / -6.0 / -5.6 % at 32K / 131K / 262K, decode cycle unchanged, +0.96 GB a
                # rank (KV pool 736K -> 497K tokens). 0 = INT8 for every call.
                export SGLANG_QWEN4_INT8_DENSE_ROWS="${SGLANG_QWEN4_INT8_DENSE_ROWS:-1024}"
            fi
            ;;
        flint)
            # RecursiveSI/flint (FlintForCausalLM, 2026-10): 49-layer MoE, 256
            # experts top-6 sigmoid + ungated shared expert, 35 SWA(513) + 14
            # full-attention NoPE layers with learned softmax sinks, 262K native.
            # Served through plugins/flint_sglang (vendor plugin ported to this
            # tree; `scripts/setup.sh` installs it). Checkpoint = our CALIBRATED
            # AWQ INT4 g64 of the BF16 base (scripts/quantize/
            # quantize_flint_awq_calib.py: AWQ scale search + GPTQ on activation
            # Grams from a reference forward; the 79.6 GB base does not fit
            # 48 GB). The earlier data-free MSE-RTN build (quantize_flint_rtn_awq
            # .py, Flint-AWQ-INT4-g64) is superseded: its always-active path
            # (attention + shared expert) was 36 % top-1 off the BF16 base and
            # looped in agentic turns (poisoned 68K prefix 11/24); the calibrated
            # build is KL 0.73 -> 0.33 and replays 0/72 (receipt benchmarks/
            # quality/flint/runaway-repetition-replay-2026-10-22.md). Same
            # 20.9 GiB, same decode.
            #  * --attention-backend triton: the only backend here with the
            #    sinks + SWAKVPool path (FlashInfer has no sinks; FA3/FA4 are
            #    Hopper/Blackwell). Triton rejects FP8 E4M3 KV on sm_86;
            #    fp8_e5m2 compiles (the gemma4-31b path) and is the default
            #    since 2026-10-31: the 14 full-attention layers read the whole
            #    KV every step, so halving their bytes is the depth lever —
            #    104.4 vs 93.2 tok/s @261,916 actual (+12 %), +5 % @131K, −1 %
            #    @32K, −4 % @1K (fixed fp8 read-side cost); pool 589K -> 1.18M.
            #    Quality parity with bf16 KV on the natural-haystack needle
            #    (131K 8/8 both arms; 252K @0.9 hits, @0.1/@0.5 miss on BOTH —
            #    Flint's own cliff past ~250K), HumanEval 29/40 vs 28/40, the
            #    256K tool probe (0.4 both, filler attractor). Receipt
            #    benchmarks/flint/kv-dtype-ab-2026-10-31.md. KV_DTYPE=auto
            #    restores bf16 KV.
            #  * MoE runner stays `auto`: the AWQ-Marlin MoE scheme asserts
            #    is_auto() and runs fused_marlin_moe — the vendor's
            #    `--moe-runner-backend triton` is for BF16/FP8 weights only.
            #  * --swa-full-tokens-ratio 0.05 (vendor B300 value; the 513-token
            #    window needs a few K SWA slots at MAX_RUNNING=1, same as gemma4).
            #  * grammar/reasoning/tool-call parsers are the plugin's `flint`
            #    trio (check_flags enforces the combination); the template
            #    defaults thinking on and accepts the `developer` role natively.
            #  * FLASHINFER_USE_CUDA_NORM=1 must be in the environment before
            #    flashinfer.norm is imported (the model refuses to load otherwise).
            #  * FLINT_STRICT_TOOLS=1: the plugin's tool grammar enforces every
            #    tool's argument schema (as if each tool were sent strict: true).
            #    Flint ignores a schema's `required` keys on its own — opencode's
            #    bash needs `description`, read needs `filePath`; the checkpoint
            #    wrote neither in 23/24 calls grammar-off AND grammar-on
            #    schema-free, 20/20 with the schema enforced (receipt
            #    benchmarks/quality/flint/tool-schema-probe-2026-10-22.json;
            #    the first docker smoke rollout lost 86 turns to it). The
            #    vendor's SWE-bench path is mini-swe-agent (bash in text, no
            #    JSON-schema tools), so this contract was never exercised there.
            #  * --triton-attention-num-kv-splits 64 (CUDA default 8): the triton
            #    decode kernel's grid is batch x kv-heads-per-rank x splits; at
            #    M=1 / TP=2 Flint has 2 KV heads per rank, so 8 splits = 16 CTAs
            #    on 82 SMs and the 14 full-attention layers walk 262K tokens
            #    almost serially. The adaptive split formula wants ~490 at 262K
            #    and is capped by this flag; bracketed 8/32/64/128 at 1K/32K/
            #    64K/131K/261,916: 64 is the knee (35.9 -> 89.5 tok/s deep,
            #    114.8 -> 147.5 @32K, 1K within 1 %; 32 = 80.3 deep, 128 = 88.1;
            #    receipts benchmarks/regression/flint-2026-10-22-kv{32,64,128}.json).
            #  * bf16 for vendor parity (AWQ-Marlin bf16 is the gemma4 path here);
            #    TP=2 is not vendor-validated — bring-up checks TP=1 vs TP=2
            #    outputs before any quality number is published.
            export FLASHINFER_USE_CUDA_NORM=1
            export FLINT_STRICT_TOOLS="${FLINT_STRICT_TOOLS:-1}"
            export SGLANG_EXTERNAL_MODEL_PACKAGE="${SGLANG_EXTERNAL_MODEL_PACKAGE:-flint_sglang}"
            #  * patch 070 (2026-11-01): a follow-up turn with <= 16 new tokens on a
            #    cached prefix >= 4K runs its full-attention layers through the
            #    split-KV verify kernel instead of the serial-prefix triton extend
            #    kernel (learned sinks folded into the LSE merge, K/V upcast on
            #    sm_86). Turn latency 318 -> 269 ms @130K, 614 -> 466 ms @253K at
            #    parity (receipt benchmarks/quality/cache-hit-extend-2026-11-01.md).
            #    Cap raised 16 -> 64 the same day (R9700 110 port): turns up to 64 new tokens
            #    run in consecutive 32-row chunks (agentic 64-token turn at 197K 442 -> 104 ms
            #    with the tokenizer cache). Longer turns and decode are untouched; 0 disables.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS:-64}"
            # 2026-11-02: prefix-aware cap — once the cached prefix is >= 32K the route takes turns of
            # up to 128 new tokens (tool results); 128-token turn at 131K / 197K: gemma4-31b 273 -> 190 /
            # 382 -> 254 ms, flint 136 -> 105 / 194 -> 121 ms; 64/96-token turns and <32K unchanged;
            # needle outputs identical. 0 keeps the single cap.
            export SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP="${SGLANG_EXTEND_SPLITKV_MAX_TOKENS_DEEP:-128}"
            # Decode KV tile (patch 083): 128 keys x 4 warps on the 14 full-attention layers (upstream 32 x 4).
            # Plain decode 115.0 -> 123.9 tok/s at 241K, flat at 34K; needle 6/6 at 131K + 195K, MMLU / HE within one
            # item of the same-session upstream arm (46 vs 47 of 57, 22 vs 23 of 30). 0 = upstream tile.
            export SGLANG_TRITON_DECODE_GROUPED_BLOCK_N="${SGLANG_TRITON_DECODE_GROUPED_BLOCK_N:-128}"
            export SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS="${SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS:-4}"
            # 2026-11-02: triton extend-attention tile for head dim 128 on sm_86 — the kernel's default
            # 64x128 / 8 warps is beaten by 128x128 / 8 (fresh prefill 3.60 -> 3.38 s @32K, 32.7 -> 30.6 s
            # @131K; exact, same kernel); 64x64 and 4-warp variants are 12-22 % slower. Preset-scoped:
            # Gemma 4 (head dim 256 / 512) is unaffected. Receipt benchmarks/profiling/flint-d128-tiles-2026-11-02/.
            export SGLANG_EXTEND_ATTN_TILE="${SGLANG_EXTEND_ATTN_TILE:-128:128,128,8}"
            # Patch 089: the per-step KV index gather walks the prefix on a token-block grid instead of
            # one program (spec cycle 14.16 -> 13.87 ms at 241K; indices identical). 0 = serial.
            export SGLANG_KV_INDEX_TOKEN_BLOCKS="${SGLANG_KV_INDEX_TOKEN_BLOCKS-1}"
            # 2026-11-02: bf16 softmax.V dot (patch 075 env; patch 011 forces fp32 on every platform, which
            # on Ampere is the TF32/FMA path). With the tile above: fresh prefill 3.62 -> 2.97 s @32K,
            # 33.0 -> 23.4 s @131K (-18 % / -29 %); decode identical. Parity: needle 3/3, MMLU 48 -> 51,
            # natural-haystack reasoning 34/51 cells on both arms over 17 repeated instances (the flipping
            # cells are Flint's greedy drift, present on fp32 too). 1 restores the fp32 dot.
            export SGLANG_EXTEND_ATTN_FP32_PV="${SGLANG_EXTEND_ATTN_FP32_PV:-0}"
            # One-pass prefill route (patch 080): extends of >= 257 rows on the 14 full-attention layers run
            # flashinfer's paged prefill over the e5m2 pool (SWA layers stay on Triton). Cold TTFT 2.94 / 23.2 /
            # 67.0 s -> 2.69 / 18.3 / 50.0 s at 32K / 131K / 250K, TPOT unchanged; two-pass gate ties (MMLU
            # 292 vs 290 of 342, HumanEval 272 vs 272 of 328, haystack needle 25 vs 25 of 30). 0 disables.
            export SGLANG_EXTEND_FLASHINFER_MIN_ROWS="${SGLANG_EXTEND_FLASHINFER_MIN_ROWS:-257}"
            # Calibrated g32 (same calibrator/cache as the g64 ship): 244K needle at depth 0.5
            # 4/4 vs 0/4, 256K haystack reasoning 71 % vs 52 % (3 runs each), MMLU-57 / HE-30 at
            # parity, decode within 2 %. g64 stays at Flint-AWQ-INT4-g64-gptq for A/Bs.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Flint-AWQ-INT4-g32-gptq}"
            QUANT="${QUANT:-awq_marlin}"
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"
            # CTX/MEM/CHUNKED honour the env so the TP=1 output check can boot the
            # 20.9 GiB ship on one card (e.g. CTX=8192 MEM=0.93 CHUNKED=2048 ... --tp 1).
            CTX="${_ENV_CTX:-262144}"; MEM="${_ENV_MEM:-0.85}"; MAX_RUNNING=1; CHUNKED="${_ENV_CHUNKED:-8192}"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            REASONING="--reasoning-parser flint"
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled"
            EXTRA_ARGS="${EXTRA_ARGS:-} --attention-backend triton --tool-call-parser flint --grammar-backend flint --enable-fp32-lm-head --swa-full-tokens-ratio ${FLINT_SWA_RATIO:-0.05} --triton-attention-num-kv-splits ${FLINT_KV_SPLITS:-64}"
            # SPEC_DECODE default ON (SPEC_DECODE=0 opts out): DFlash2 block-diffusion drafter (incoai/Flint-DFlash2,
            # 0.4B bf16, block 8 -> 7 drafts, lossless; target layers 5/15/26/36/46).
            # Flint inherits the EAGLE3 hidden-state capture from Qwen3MoeForCausalLM,
            # so no plugin change; the draft must stay unquantized (it would inherit the
            # target's AWQ method). Flint's pool is 4.5x the window, so the draft fits
            # at the full 262K unlike the 24 GB-OOM presets. R9700 gate on their FP8
            # Flint: 1.3-2.4x decode at 14..197K, accept 3.5-3.7, caps 3/3 (2026-11-09).
            # Gate here: natural-text decode ladder vs no-spec, caps, haystack needle +
            # reasoning, greedy identity (cache_hit_crossarm) before any default flip.
            # Default flip: natural-text decode 1.4-1.7x at parity, then a 30-instance
            # SWE-bench Lite omp sample paired against the no-spec cell: 20/30 resolved in
            # both arms (same ids), median rollout 505 -> 386 s, 0 walls / errors.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                FLINT_DRAFT="${FLINT_DRAFT:-$MODELS_DIR/drafts/flint-dflash2}"
                [[ -f "$FLINT_DRAFT/config.json" ]] || { echo "ERROR: flint SPEC_DECODE: DFlash2 draft not found at $FLINT_DRAFT" >&2; exit 1; }
                # --speculative-attention-mode decode as on the qwen38 DSpark / qwen36 DFlash
                # arms: the first Flint arm (prefill-mode verify,
                # 2026-11-09 05:50) held accept 3.5-4.4 but decoded 0.43x/0.13x/0.10x of no-spec
                # at 32K/131K/262K (+9 % at 1K) -- the 8-token verify went through the extend
                # path over the whole KV each step.
                EXTRA_ARGS="$EXTRA_ARGS \
                    --speculative-algorithm DFLASH \
                    --speculative-draft-model-path $FLINT_DRAFT \
                    --speculative-draft-model-quantization unquant \
                    --speculative-attention-mode ${FLINT_SPEC_ATTN:-decode}"
                # Overlap schedule stays ON for the Flint spec arm (FLINT_SPEC_OVERLAP=0 adds
                # --disable-overlap-schedule back): that flag is a boot requirement of the
                # DeltaNet hybrids only. Spec cycle 16.4 -> 15.0 ms at 34K, 22.6 -> 21.3 ms
                # at 241K; MMLU / HumanEval / haystack needle tie.
                [[ "${FLINT_SPEC_OVERLAP:-1}" == "1" ]] || EXTRA_ARGS="$EXTRA_ARGS --disable-overlap-schedule"
                # Patch 081: grouped (GQA) target verify -- one pass over each KV head
                # serves all of its query heads (16 Q / 2 KV per rank). DFlash2 natural-text
                # decode 105 -> 126 tok/s at 131K, 82 -> 116 at 262K vs the per-head verify;
                # MMLU / HumanEval / haystack needle tie over two interleaved passes. 0 = per-head.
                export SGLANG_VERIFY_SHARED_KV_CUDA="${SGLANG_VERIFY_SHARED_KV_CUDA:-1}"
                # Patch 082: the 35 sliding-window layers take the grouped verify too (default
                # on; SGLANG_VERIFY_SHARED_KV_SWA=0 = extend-kernel fallback). Spec cycle
                # 15.0 -> 11.6 ms at 34K, 21.2 -> 18.1 ms at 241K; MMLU / HumanEval / needle tie.
                # Patch 085: prefix tile of the grouped verify, 8 heads x 128 keys on 8 warps
                # (the kernel's table has no 128-wide entry -> untuned 4 x 64). Spec cycle
                # 14.45 -> 13.6 ms at 128K, 18.1 -> 16.4 ms at 241K, flat at 34K; MMLU /
                # HumanEval / needle tie over two passes. Empty = the kernel's table.
                export SGLANG_VERIFY_SHARED_KV_TILE="${SGLANG_VERIFY_SHARED_KV_TILE-8,128,8}"
                # Patch 086: stage-1 split bound 40 = 80 programs (two head blocks), one per GA102 SM
                # (cycle 16.4 -> 15.6 ms at 241K; 48 falls off a cliff). Empty = the upstream 32.
                export SGLANG_VERIFY_SHARED_KV_MAX_SPLITS="${SGLANG_VERIFY_SHARED_KV_MAX_SPLITS-40}"
                # Patch 087: the draft's 5 attention layers run the extend kernel on a block of a few
                # rows; a 16-row tile instead of the 128-row prefill tile takes them 1.47 -> 0.40 ms
                # per cycle (cycle 11.7 -> 10.6 ms at 34K, 15.8 -> 14.8 ms at 241K; MMLU / HumanEval /
                # needle tie). Applies to extends of <= 16 rows only. Empty = the arch table.
                export SGLANG_EXTEND_ATTN_SMALL_TILE="${SGLANG_EXTEND_ATTN_SMALL_TILE-16:16,128,4}"
                # Patch 088: 3 Triton pipeline stages on the verify stage-1 KV loop (4.62 -> 3.94 ms per
                # cycle at 241K, cycle 14.7 -> 14.2 ms; 2 stages 4.46, 4 = 3, 5 regresses). Empty = 1.
                export SGLANG_VERIFY_SHARED_KV_STAGES="${SGLANG_VERIFY_SHARED_KV_STAGES-3}"
            fi
            ;;
        qwen35-dense)
            # Qwen3.5-27B Dense AWQ (R9700 self-cal at hf-mattbucci/Qwen3.5-
            # 27B-AWQ-4bit-calibrated). Older sibling of qwen36-dense —
            # Qwen3.5 family, not Qwen3.6. Vision regressed on the
            # validator-patch (basic+thinking only); fine for SWE-bench since
            # codegen is text-only.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.5-27B-AWQ-4bit-calibrated}"
            CTX=32768; MEM=0.80; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-8}"
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            ;;
        qwen35-moe)
            # patch 071 (2026-11-01): W4A8 prefill on the dense AWQ-Marlin linears — fresh-prefill
            # TTFT 2.58 -> 2.39 s @32K, 18.0 -> 17.0 s @131K (-5 %), decode identical, MMLU 49/57,
            # HE 30/30, needle 3/3 (receipt benchmarks/fleet-w4a8-2026-11-01/). 0 disables.
            export SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS="${SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS:-2048}"
            # Repointed 2026-05-02 from local Apr-14 REAP-AWQ (broken thinking
            # — Open-Platypus calibration stripped <think> tags) to the recal
            # built with `balanced_thinking_vision` recipe + llava_instruct
            # loader fix (18.22h CPU GPTQ then CT→AWQ). 3/3 PASS Ampere TP=1
            # / 8K: basic finish=stop, thinking 3145 tok finish=stop, vision
            # saw red+circle+round. Cerebras's REAP variant (unlike the
            # atbender Qwen3.6-VL-REAP-26B that strips its tower) retained
            # 333 visual tensors so vision is functional after this recal.
            # 2026-05-03: Repointed to canonical hf-mattbucci/Qwen3.5-28B-A3B
            # -REAP-AWQ name (symlinked to the local descriptive build dir);
            # matches our shipped HF mirror (mattbucci/Qwen3.5-28B-A3B-REAP-
            # AWQ commit 2cf434c8) so launch.sh paths align with HF naming
            # convention.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.5-28B-A3B-REAP-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.80; MAX_RUNNING=4; CHUNKED=8192; DECODE_STEPS=4
            # Default bumped 4 -> 8 at the v0.5.14 flip (2026-06-26): v0.5.14's
            # extra_buffer mamba-radix cache reserves `mamba_ratio` (=5) slots/req,
            # so max_num_reqs = max_mamba_cache_size // 5; size 4 -> 0 servable (boot
            # RuntimeError). 8 -> 1 req (single-user 256K target). Harmless on the
            # v0.5.13 rollback (just a slightly larger cache). Override QWEN35_MAMBA_CACHE.
            MAMBA_CACHE="--max-mamba-cache-size ${QWEN35_MAMBA_CACHE:-8}"
            REASONING="--reasoning-parser qwen3"
            # 2026-06-07: CUDA graph ENABLED — same stale-disable fix as the
            # qwen36 family (DeltaNet+MoE hybrid; ~4x single-user 256K decode,
            # 5/5 capabilities under graph replay). bs=1 capture.
            # 2026-11-02: prefill CUDA graph (breakable, bs-1 captures for 8-128-token
            # extends) — agentic 1-token turn 78 / 88 / 83 -> 32 / 34 / 38 ms at
            # 32K / 131K / 197K, 64-token 77 / 84 / 89 -> 29 / 45 / 53 ms; MMLU 46/57,
            # HE 30/30, needle 3/3, caps 5/5 (benchmarks/profiling/multiturn-cache-2026-11-01/).
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill 128"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            ;;
        qwen3-ream)
            # 2026-05-07: bake --cuda-graph-backend-prefill disabled for TP=1 cold-fit.
            # Same awq_marlin MoE + piecewise CUDA graph regression as coder-30b
            # (TP=1 inference collapses to ~1 tok/s with piecewise enabled).
            # When TP=2 returns this can be revisited — the original preset
            # (which omits this flag) was tuned for TP=2/256K where piecewise
            # captures cleanly and gives ~74 tok/s headline throughput.
            # Tracked in README Known Issues.
            MODEL="${MODEL:-$MODELS_DIR/Qwen3-30B-Instruct-2507-REAM-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.85; MAX_RUNNING=32; CHUNKED=4096; DECODE_STEPS=8
            REASONING="--reasoning-parser qwen3"
            # Qwen3-30B-Instruct uses qwen25 JSON-in-<tool_call> format (vs qwen3-coder XML).
            # --sampling-defaults model: checkpoint ships temp 0.7/top_k 20/top_p 0.8;
            # without it SGLang generic defaults apply and agentic sessions fall into
            # the int4 degenerate-repeat trap (116x identical glob calls, 2026-07-17) —
            # same anti-repetition lever the thinking presets carry.
            EXTRA_ARGS="${EXTRA_ARGS:-} --cuda-graph-backend-prefill disabled --tool-call-parser qwen --sampling-defaults model"
            ;;
        qwen36)
            # patch 071 (2026-11-01): W4A8 prefill on the dense AWQ-Marlin linears (attention
            # projections; the experts stay Marlin-MoE) — TTFT 16.7 -> 15.9 s @131K (-5 %),
            # decode identical, MMLU 53/57, HE 29/30, needle 3/3 (benchmarks/fleet-w4a8-2026-11-01/). 0 disables.
            export SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS="${SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS:-2048}"
            # Qwen3.6-35B-A3B (thinking + vision): 256-expert hybrid DeltaNet
            # + gated attn, 3B active, 262K native context. Loads as
            # Qwen3_5MoeForConditionalGeneration.
            #
            # 2026-05-26: default switched to native AWQ-Marlin (the fleet's
            # standard path). The prior CT (compressed-tensors) default hit a
            # v0.5.12 MoE-loader bug — KeyError: experts.w2_weight_packed, since
            # patch 028's per-expert key map handles AWQ suffixes (qweight/qzeros/
            # scales) but not CT's weight_packed. Rebuilt from the BF16 base:
            # fresh GPTQ W4A16 (1024-tok x 256-sample, moe_calibrate_all_experts,
            # thinking_vision recipe) -> convert_moe_ct_to_awq -> merge BF16
            # vision tower. 5/5 PASS (basic+tool_call+thinking+vision+video) at
            # TP=2/256K (benchmarks/quality/qwen36-awq-marlin-rebuild-v0512.json).
            # NOTE: the 144 "zero-scale" check_awq_scales flags are inherent
            # base-model expert sparsity (gate/up channels are 7.8e-38 in the
            # BF16 base, faithfully flushed to 0 in fp16 AWQ) — NOT under-cal.
            #
            # On TP=1 / 24 GB the default CTX=262K OOMs ("Not enough memory")
            # — use the qwen36-tp1 preset variant below for cold-launch on a
            # single card.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.6-35B-A3B-AWQ}"
            QUANT="${QUANT:-awq_marlin}"
            # fp8_e4m3 KV (the fleet default): the garbage that forced fp16 here
            # on an early build does not reproduce — 148.6 -> 186.2 tok/s @262K,
            # pool 882K -> 1.76M tokens, quality gate at parity
            # (benchmarks/quality/qwen36-kvgate-*). KV_DTYPE=auto restores fp16.
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e4m3}"
            # Cross-team breadcrumb (R9700 commit 6de2ff9): DECODE_STEPS=32 +
            # DeltaNet + thinking crashes scheduler on RDNA4; their fix was
            # =8. Ampere TP=2 thinking-mode 4/4 PASS at =32 (2026-05-09).
            CTX=262144; MEM=0.80; MAX_RUNNING=8; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-32}"
            REASONING="--reasoning-parser qwen3"
            # 2026-06-07: CUDA graph ENABLED (was --disable-cuda-graph — stale,
            # defensive baggage). The DeltaNet+MoE hybrid captures cleanly on
            # v0.5.12/Ampere TP=2 and validates 5/5 (basic+tool+thinking+vision+
            # video) under graph replay. Single-user decode 31 -> 129 tok/s
            # @262K (4.15x; TPOT 32.1 -> 7.8 ms), flat curve becomes the correct
            # attention-bound one (5.7 ms @1K -> 7.8 ms @262K). bs=1 capture
            # (single-user 256K is the target); piecewise stays OFF (the
            # MoE-marlin TP regression qwen3-ream documents). MEM 0.85 -> 0.80
            # for graph+warmup headroom — the 0.85 config died at the final init
            # step with avail 2.9 GB (KV pool still ~900K >> 262K at 0.80).
            # 2026-11-02: prefill CUDA graph (breakable, bs-1 captures for 8-128-token
            # extends) — the flashinfer extend of a cache-hit follow-up turn was launch-bound.
            # Agentic 1-token turn 77 / 89 / 83 -> 32 / 37 / 37 ms at 32K / 131K / 197K,
            # 64-token 75 / 83 / 87 -> 29 / 43 / 51 ms; MMLU 54/57, HE 30/30, needle 3/3,
            # caps 5/5 (benchmarks/profiling/multiturn-cache-2026-11-01/). The bucket list is
            # the token-count capture list — without it the capture silently disables.
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 8 16 32 64 128 --cuda-graph-max-bs-prefill 1 --cuda-graph-max-seq-len-prefill ${PREFILL_GRAPH_MAX_SEQ:-262144}"
            # 2026-05-13: bakeoff p13 ran qwen36 x claw at 1/300 = 0.3%. Forensics
            # (286/300 .claw-only diffs) showed the model emits valid
            # <function=NAME><parameter=...>VAL</parameter></function> tool tags
            # but without --tool-call-parser SGLang serves them as raw text;
            # claw treats them as commentary and never executes any edit.
            # Coder-30B/REAP-25B work in claw because their presets already
            # carry this flag. Add it here so qwen36 routes correctly.
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            # MTP draft default ON (SPEC_DECODE=0 opts out): the checkpoint's own multi-token-prediction head, which the
            # AWQ conversion dropped, extracted from the original repo (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-35B-A3B;
            # after the M4 rig's finding). An EAGLE-style draft: one full-attention block, the target's embedding and
            # LM head shared, a one-layer KV pool of its own. Natural-text decode 286 / 261 / 220 / 184 -> 362 / 288 / 254 / 210
            # tok/s at 1K / 32K / 131K / 250K (3 steps); pool 1.26M tokens (1.76M plain), cold TTFT +8 %; MMLU 53 vs 50 of 57.
            # (The 2026-05 DFlash opt-in that lived here capped the window at 32K and used a flag v0.5.23 no longer has.)
            # Gate draft vs plain in one session: caps 5/5 both, HumanEval 30/30 both, needle 6/6 to 229K, 256K
            # reasoning 9/9. Receipts benchmarks/qwen-mtp-2026-11-30/. Without the draft directory the preset serves plain.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                QWEN_MTP="${QWEN_MTP:-$MODELS_DIR/drafts/Qwen3.6-35B-A3B-mtp}"
                if [[ -f "$QWEN_MTP/config.json" ]]; then
                    EXTRA_ARGS="$EXTRA_ARGS \
                        --speculative-algorithm NEXTN \
                        --speculative-draft-model-path $QWEN_MTP \
                        --speculative-draft-model-quantization unquant \
                        --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
                        --speculative-attention-mode decode"
                else
                    echo "NOTE: qwen36: no MTP draft at $QWEN_MTP, serving without one (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-35B-A3B)" >&2
                fi
            fi
            ;;
        qwen36-ream)
            # Qwen3.6-REAM-A3B-AWQ — Qwen3.6 base with Samsung SAIL REAM
            # merge to 192 experts. Distinct from `qwen3-ream` (which is
            # Qwen3-30B-Instruct-2507-REAM, an older Qwen3 base with REAM
            # applied) and from `qwen36` (full 256-expert Qwen3.6 MoE).
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Qwen3.6-REAM-A3B-AWQ}"
            QUANT="awq_marlin"
            CTX=262144; MEM=0.80; MAX_RUNNING=4; CHUNKED=8192; DECODE_STEPS=32
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-32}"
            REASONING="--reasoning-parser qwen3"
            # 2026-06-07: CUDA graph ENABLED — same stale-disable fix as qwen36
            # (Qwen3.6 DeltaNet+MoE captures cleanly @ v0.5.12/Ampere TP=2, 5/5
            # capabilities under graph replay, ~4x single-user 256K decode).
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled"
            EXTRA_ARGS="${EXTRA_ARGS:-} --tool-call-parser qwen3_coder"
            # MTP draft default ON (SPEC_DECODE=0 opts out): the Qwen3.6-35B-A3B checkpoint's MTP head works on the
            # merged-expert model too. Natural-text decode 287 / 262 / 222 / 184 -> 344 / 299 / 241 tok/s at 1K / 32K /
            # 131K (250K: 260 on a 3.35-token-a-cycle sample; about 200 at the usual 2.6); pool 1.65M tokens (2.18M
            # plain). Gate head vs plain: caps 5/5, HumanEval 30/30, MMLU 46/46, needle 6/6 to 229K; the 256K reasoning
            # probe is 8/9 on both arms (the same multikey cell at 234K). Without the directory the preset serves plain.
            if [[ "${SPEC_DECODE:-1}" != "0" ]]; then
                QWEN_MTP="${QWEN_MTP:-$MODELS_DIR/drafts/Qwen3.6-35B-A3B-mtp}"
                if [[ -f "$QWEN_MTP/config.json" ]]; then
                    EXTRA_ARGS="$EXTRA_ARGS \
                        --speculative-algorithm NEXTN \
                        --speculative-draft-model-path $QWEN_MTP \
                        --speculative-draft-model-quantization unquant \
                        --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
                        --speculative-attention-mode decode"
                else
                    echo "NOTE: qwen36-ream: no MTP draft at $QWEN_MTP, serving without one (scripts/specforge/extract_qwen_mtp.py Qwen/Qwen3.6-35B-A3B)" >&2
                fi
            fi
            ;;
        north-mini)
            # CohereLabs North-Mini-Code-1.0 (Cohere2MoeForCausalLM): 49 layers,
            # 128 experts top-8, sliding window 4096 on three layers of four.
            # Checkpoint = our GPTQ W4A16 g128 of the BF16 base (scripts/quantize/
            # quantize_north_mini_code.py), 16 GB. The serving tree has the model
            # and the cohere_command4 parsers natively. Triton attention is the
            # backend with the sliding-window pool here; the SWA ratio and the
            # parser pair follow R9700's validated preset for the FP8 build.
            MODEL="${MODEL:-$MODELS_DIR/North-Mini-Code-1.0-AWQ}"
            QUANT="awq_marlin"
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            KV_DTYPE="${_ENV_KV_DTYPE:-fp8_e5m2}"
            CTX="${_ENV_CTX:-262144}"; MEM="${_ENV_MEM:-0.85}"; MAX_RUNNING=1; CHUNKED="${_ENV_CHUNKED:-4096}"
            WATCHDOG=1800
            REASONING="--reasoning-parser cohere_command4"
            CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled"
            EXTRA_ARGS="${EXTRA_ARGS:-} --attention-backend triton --tool-call-parser cohere_command4 --swa-full-tokens-ratio ${SWA_FULL_TOKENS_RATIO:-0.0625}"
            ;;
        nemotron3-omni)
            # Nemotron-3-Nano-Omni-30B-A3B-Reasoning AWQ (mattbucci, calib-device
            # build 2026-06-16). arch NemotronH_Nano_Omni_Reasoning_V3 = Mamba2-
            # Transformer hybrid MoE (23 Mamba + 23 MoE + 6 attn, 128 routed +1
            # shared expert, top-6) + CRADIO vision/video + Parakeet audio.
            # Native AWQ gemm group_size=64; ONLY MoE/MLP quantized — Mamba2,
            # attention, and the vision+audio towers stay BF16 (verified via the
            # safetensors index: layers 0/2/5 qweight=0; vision/radio/encoder
            # qweight=0; check_awq_scales 5934 scales 0-flagged). Thinking ON by
            # default (<think>, reasoning parser nemotron_3). Richest modality set
            # in the catalog — adds AUDIO. Audio needs librosa (installed).
            # Mamba2-hybrid → keep a mamba cache; multimodal → --enable-multimodal
            # + --trust-remote-code (custom processing.py/audio_model.py).
            # ⚠ 256K-on-triton needs R9700 patch 047 (hybrid v_head_dim); trying
            # FlashInfer (default) first — graft 047 if 256K OOMs/errs on triton.
            MODEL="${MODEL:-$MODELS_DIR/hf-mattbucci/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-AWQ}"
            # MUST force moe_wna16 — the auto-detected awq_marlin path FAILS on this
            # model on BOTH v0.5.13 and v0.5.14: the int4 MoE doesn't TP-shard under
            # awq/marlin (22.6 GB/card OOM) and the shared-expert down_proj intermediate
            # 3712 shards to 1856 @TP=2, which is not divisible by Marlin min_thread_k=128.
            # moe_wna16 TP-shards the packed int4 MoE and accepts the 1856 shape (patches
            # 052 non-gated squared-ReLU + 053 EVS video). This was the QUANT=moe_wna16
            # override used for the 6/6 validation, now baked in (was missing from the
            # preset → plain `launch.sh nemotron3-omni` always 1856'd). See
            # benchmarks/nemotron3-omni-awq-serve-2026-06-16.md.
            QUANT="${QUANT:-moe_wna16}"
            # bfloat16, the base's own dtype: in float16 an activation overflows on
            # some ordinary inputs and the prefill returns NaN logits (found on omp's
            # first SWE-bench request: an 18-token CRLF code snippet is enough).
            DTYPE="${_ENV_DTYPE:-bfloat16}"
            CTX=262144; MEM=0.85; MAX_RUNNING=1; CHUNKED=4096
            MAMBA_CACHE="--max-mamba-cache-size ${MAMBA_CACHE_SIZE:-32}"
            REASONING="--reasoning-parser nemotron_3"
            CHAT_TEMPLATE="--chat-template \$MODEL/chat_template.jinja"
            EXTRA_ARGS="${EXTRA_ARGS:-} --enable-multimodal --tool-call-parser qwen3_coder --trust-remote-code"
            # [069] INT8 lm_head OFF here: 65536 x 2688 per rank (0.35 GB) — the Marlin W8
            # gemm costs more than the bf16 gemv saves at this shape (2026-10-31 tripwire:
            # 100.8 -> 98.1 / 99.6 -> 97.9 / 93.1 -> 91.3 tok/s). Every other head is a win.
            export SGLANG_LM_HEAD_INT8=0
            # [090] shared + routed experts on one stream: upstream's alt-stream overlap stretches
            # the INT4 routed gate/up kernel at TP=2 (89.7 -> 106.9 tok/s at 262K serial). 1 = upstream.
            export SGLANG_NEMOTRON_MOE_STREAM_OVERLAP="${SGLANG_NEMOTRON_MOE_STREAM_OVERLAP:-0}"
            # [092] shared-expert AWQ weights dequantized once at load, not every step (bit-identical,
            # ~460 MB per rank): 106.7 -> 115.0 tok/s at 262K, +8 % at every depth. 0 = per-step.
            export SGLANG_AWQ_CACHE_DEQUANT="${SGLANG_AWQ_CACHE_DEQUANT:-1}"
            # [095] decode-time int4 MoE GEMV: 136.1 -> 196.1 tok/s at 262K, 151 -> 228 at 1K; gate at parity
            # (MMLU 53 vs 51 / 57, HumanEval 30/30, 256K reasoning identical per length). 0 = Triton path.
            export SGLANG_MOE_GEMV_INT4="${SGLANG_MOE_GEMV_INT4:-1}"
            ;;
        *)
            echo "Unknown model: $1"
            echo "Run with -h for available models."
            exit 1
            ;;
    esac
}

# --- Parse arguments ---
# CLI flags are collected into *_OVERRIDE vars first, then applied AFTER the
# preset so CLI always wins. Preset-only fields (MODEL, QUANT, CHAT_TEMPLATE,
# REASONING, CUDA_GRAPH, MAMBA_CACHE, WARMUP) are left to the preset.
PRESET=""
CTX_OVERRIDE=""
PORT_OVERRIDE=""
MEM_OVERRIDE=""
MAX_RUNNING_OVERRIDE=""
DECODE_STEPS_OVERRIDE=""
CHUNKED_OVERRIDE=""
WATCHDOG_OVERRIDE=""
TP_OVERRIDE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            head -17 "$0" | tail -16
            exit 0
            ;;
        --context-length) CTX_OVERRIDE="$2"; shift 2 ;;
        --port) PORT_OVERRIDE="$2"; shift 2 ;;
        --mem-fraction) MEM_OVERRIDE="$2"; shift 2 ;;
        --max-running) MAX_RUNNING_OVERRIDE="$2"; shift 2 ;;
        --decode-steps) DECODE_STEPS_OVERRIDE="$2"; shift 2 ;;
        --chunked-prefill) CHUNKED_OVERRIDE="$2"; shift 2 ;;
        --watchdog) WATCHDOG_OVERRIDE="$2"; shift 2 ;;
        --tp) TP_OVERRIDE="$2"; shift 2 ;;
        -*)
            echo "Unknown option: $1"; exit 1 ;;
        *)
            if [[ -z "$PRESET" ]]; then
                PRESET="$1"; shift
            else
                echo "Unexpected argument: $1"; exit 1
            fi
            ;;
    esac
done

if [[ -z "$PRESET" ]]; then
    echo "Usage: $0 <model> [options]"
    echo "Run with -h for available models."
    exit 1
fi

apply_preset "$PRESET"

# Apply CLI overrides after preset so CLI always wins.
[[ -n "$CTX_OVERRIDE" ]] && CTX="$CTX_OVERRIDE"
[[ -n "$PORT_OVERRIDE" ]] && PORT="$PORT_OVERRIDE"
[[ -n "$MEM_OVERRIDE" ]] && MEM="$MEM_OVERRIDE"
[[ -n "$MAX_RUNNING_OVERRIDE" ]] && MAX_RUNNING="$MAX_RUNNING_OVERRIDE"

# GDN / Mamba conv-state dtype follows the model dtype (2026-10-31). SGLang's default
# conv state is bf16; our GDN presets run fp16 weights, so the fused "GDN decode
# QKVZ/BA unpack + indexed Conv1D" path logged a dtype-mismatch fallback on every
# one of them. Matched: +1.1..1.4 % decode at 1K / 32K / 262K on qwen38 and
# qwen36-dense at quality parity (benchmarks/pcie-hostread-2026-10-31.md).
# Env override still wins; no effect on presets without linear-attention layers.
export SGLANG_MAMBA_CONV_DTYPE="${SGLANG_MAMBA_CONV_DTYPE:-$DTYPE}"
[[ -n "$DECODE_STEPS_OVERRIDE" ]] && DECODE_STEPS="$DECODE_STEPS_OVERRIDE"
[[ -n "$CHUNKED_OVERRIDE" ]] && CHUNKED="$CHUNKED_OVERRIDE"
[[ -n "$WATCHDOG_OVERRIDE" ]] && WATCHDOG="$WATCHDOG_OVERRIDE"
[[ -n "$TP_OVERRIDE" ]] && TP="$TP_OVERRIDE"

# NGRAM=1 opt-in: draft-FREE n-gram spec-decode (CPU trie, no draft weights →
# stays at 256K; lossless — target verifies every token). Does NOT collapse at
# depth like model-draft spec; on the FULL coder-30b it's ~2.6x no-spec @172K
# copy-heavy (receipt benchmarks/ngram-copyheavy-at-depth-2026-06-15.md). Disables
# the overlap scheduler → opt-in (neutral-to-negative on novel-text decode).
# FULL Qwen3-Coder-30B ONLY (coder-30b / coder-30b-eval = the 128-expert base).
# The benefit is gated by the model's COPY FIDELITY (n-gram acceptance):
#  - full coder-30b copies verbatim → accept len 6-7.6 → big win.
#  - REAP/REAM-pruned coders (coder-reap-25b / coder-30b-ream, 96e) copy less
#    faithfully → accept ~2 → NET-NEGATIVE (measured: slower than no-spec at BOTH
#    draft=8 and draft=4), so they're excluded from the allowlist.
#  - DeltaNet thinkers (qwen36*/qwen35-moe): recurrent verify is sequential in
#    num-draft-tokens → net-negative regardless of acceptance (R9700 verify-wall).
# Tune draft tokens via NGRAM_DRAFT (default 8; lower toward the accept len).
if [[ -n "${NGRAM:-}" ]]; then
    case "$PRESET" in
        coder-30b|coder-30b-eval)
            EXTRA_ARGS="$EXTRA_ARGS --speculative-algorithm NGRAM --speculative-num-draft-tokens ${NGRAM_DRAFT:-8}"
            echo "NGRAM spec-decode ENABLED for $PRESET (draft tokens ${NGRAM_DRAFT:-8})" ;;
        *)
            echo "WARN: NGRAM=1 ignored for '$PRESET' — only the FULL Qwen3-Coder-30B presets (coder-30b/coder-30b-eval) benefit. Pruned coders (reap/ream) measure net-negative; DeltaNet (qwen36*/qwen35-moe) is incompatible." ;;
    esac
fi

# ReplaySSM spec verify (issue #46), DEFAULT ON for the GDN MTP presets whose greedy outputs it leaves byte-identical:
# --enable-linear-replayssm-spec replays the GDN recurrence from compact per-draft records instead of materializing
# every draft's intermediate state. qwen38-spec cycle 19.36 / 21.13 / 32.75 -> 17.63 / 19.43 / 31.03 ms at 1K / 32K /
# 256K, qwen36-dense-spec 19.44 / 21.05 / 32.73 -> 17.40 / 19.33 / 30.98 (same-session A/B, outputs identical at every
# depth), KV pool +10 %; qwen38 gate caps 5/5, MMLU 30/30, HumanEval 24/25, needle 9/9 to 250K. qwen36 / qwen36-ream
# change greedy outputs under it (MoE path; cycle -7..-14 %) and passed their own off/on gate in one session: caps 5/5
# both arms, MMLU-57 51 -> 50 / 47 -> 48, HumanEval 30/30, needle 9/9 to 250K. QWEN_RSSM=0 opts out.
# Receipts benchmarks/regression/*-spec-2026-12-05-ab-{base,rssm}.json, benchmarks/quality/*rssm*.json.
if [[ "${QWEN_RSSM:-1}" != "0" && "$EXTRA_ARGS" == *"--speculative-algorithm NEXTN"* ]]; then
    case "$PRESET" in
        qwen38|qwen38-27b|qwopus38|qwopus38-27b|qwen36-dense|qwen36-27b|qwen36|qwen36-ream)
            EXTRA_ARGS="$EXTRA_ARGS --enable-linear-replayssm-spec" ;;
    esac
fi

# Resolve chat template (deferred $MODEL expansion)
CHAT_TEMPLATE=$(eval echo "$CHAT_TEMPLATE")

# --- Setup environment ---
activate_conda
setup_nvidia_env

echo "=============================================="
echo "$PRESET — SGLang TP=$TP on RTX 3090"
echo "PyTorch $(python -c 'import torch; print(torch.__version__)')"
echo "Model:  $MODEL"
echo "Quant:  ${QUANT:-none}  Context: $CTX  Port: $PORT"
echo "=============================================="

# --- Build command ---
# SGLANG_SECURE_LAUNCH=1 (the OCI image default; see docker/) swaps in the
# hardened launcher: file-backed API keys that never touch argv, refusal of
# protected server options, loopback-pinned NCCL. Bare metal defaults to 0 and
# behaves exactly as before. Under secure launch, --trust-remote-code and
# --enable-metrics are env-governed (SGLANG_TRUST_REMOTE_CODE /
# SGLANG_ENABLE_METRICS) — the launcher refuses them on argv — so they are
# appended here only on the bare-metal path.
SGLANG_SECURE_LAUNCH="${SGLANG_SECURE_LAUNCH:-0}"
case "$SGLANG_SECURE_LAUNCH" in
    0|1) ;;
    *) echo "ERROR: SGLANG_SECURE_LAUNCH must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
    CMD=(/usr/local/libexec/sglang-cuda/secure-launch.py)
else
    CMD=(python -m sglang.launch_server)
fi
CMD+=(
    --model-path "$MODEL"
    --tensor-parallel-size "$TP"
    --dtype "$DTYPE"
    --kv-cache-dtype "$KV_DTYPE"
    --context-length "$CTX"
    --mem-fraction-static "$MEM"
    --max-running-requests "$MAX_RUNNING"
    --chunked-prefill-size "$CHUNKED"
    --num-continuous-decode-steps "$DECODE_STEPS"
    --watchdog-timeout "$WATCHDOG"
    --port "$PORT"
    --host 0.0.0.0
    # v0.5.17 auto-resolves the multimodal feature transport to cuda_ipc on
    # single-node CUDA; its fd passing uses pidfd_getfd, which Yama
    # ptrace_scope=1 (this host) and docker's default seccomp both forbid
    # between sibling processes — the TP scheduler dies on the FIRST vision/
    # video request while every text probe stays green (caught by the v0.5.17
    # fleet caps probe on gemma4). Pin the v0.5.16 behavior; cuda_ipc is a
    # future opt-in perf lever once the pidfd story works here (it also
    # reserves SGLANG_MM_FEATURE_CACHE_MB=1024 on GPU0, which our 90% VRAM
    # budget has not priced in).
    --mm-feature-transport cpu
)
if [[ "$SGLANG_SECURE_LAUNCH" == "0" ]]; then
    CMD+=(--trust-remote-code --enable-metrics)
fi
# Custom all-reduce: ON by default since 2026-10-31. It broke cuda-graph capture on
# 3090 TP=2 from v0.5.11 (`Capture cuda graph failed: invalid argument` at
# custom_all_reduce.cuh:508, receipt benchmarks/allreduce-accel-null-2026-06-15.md);
# re-tested at the v0.5.22 rebase (driver 595) it captures and is the largest single
# decode lever on the rig — qwen38 78.0 -> 86.3 / 73.2 -> 80.5 / 54.4 -> 58.3 tok/s at
# 1K / 32K / 262K (+10.6 / +10.0 / +7.2 %, the NCCL allreduce share of the step), quality
# parity (benchmarks/custom-allreduce-2026-10-31.md). DISABLE_CUSTOM_AR=1 restores the
# old --disable-custom-all-reduce; ENABLE_CUSTOM_AR is a no-op now. Re-test at every rebase.
[[ -n "${DISABLE_CUSTOM_AR:-}" ]] && CMD+=(--disable-custom-all-reduce)

# Friendly model name for OpenAI-compatible API consumers (eg. opencode).
# Defaults to the preset name; override with SERVED_NAME=foo.
SERVED_NAME="${SERVED_NAME:-$PRESET}"
[[ -n "$SERVED_NAME" ]] && CMD+=(--served-model-name "$SERVED_NAME")

[[ -n "$QUANT" ]] && CMD+=(--quantization "$QUANT")
[[ -n "$TOKENIZER" ]] && CMD+=($TOKENIZER)
[[ -n "$MAMBA_CACHE" ]] && CMD+=($MAMBA_CACHE)
[[ -n "$CHAT_TEMPLATE" ]] && CMD+=($CHAT_TEMPLATE)
[[ -n "$REASONING" ]] && CMD+=($REASONING)
# Thinking serving defaults (adopted 2026-06-07, cross-team with R9700). A
# non-empty REASONING (--reasoning-parser) marks a thinking model; for those:
#  * --sampling-defaults model — use the checkpoint's own recommended sampling
#    (Qwen3.6 ships temp 1.0 / top_p 0.95 / top_k 20) instead of SGLang's
#    generic temp 1.0 / top_p 1.0 / top_k -1 (untruncated tail). The model's
#    top_p/top_k truncation curbs the int4 overthinking / degenerate-repeat
#    failure mode (arXiv:2606.00206) and avoids the temp=0 "</think> Paris
#    </think> Paris…" greedy-decode loop R9700 documented. No token cap, so
#    deep single-user 256K reasoning (qwen36 family, 100% to 255K) is untouched.
#    Only added if the preset/caller didn't already set --sampling-defaults.
#  * STRICT_THINK=1 (opt-in) — --enable-strict-thinking, letting a per-request
#    custom_params.thinking_budget bound the think-loop. ONLY for agentic
#    multi-turn tool-use where int4 thinking spirals without committing the
#    edit (R9700: budget≈300 turned 0→1 applied edits). Deliberately NOT a
#    default: a ~300-token cap would gut our 256K deep-reasoning win. Leave
#    OFF for reasoning / 256K decode workloads.
#  * THINK_DEFAULT (preset-set JSON, e.g. gemma4 '{"enable_thinking": true}')
#    — --default-chat-template-kwargs so a client that sends no thinking
#    kwarg still gets the model's maximum thinking (bake-off policy: every
#    scaffold runs max thinking; evals/swebench/scaffold_request_audit.py).
#    Qwen3.5/3.6/3.8 templates already default thinking on (3.8: xhigh).
if [[ -n "$REASONING" ]]; then
    [[ "${EXTRA_ARGS:-}" != *--sampling-defaults* ]] && CMD+=(--sampling-defaults model)
    [[ -n "${STRICT_THINK:-}" ]] && CMD+=(--enable-strict-thinking)
    [[ -n "$THINK_DEFAULT" && "${EXTRA_ARGS:-}" != *--default-chat-template-kwargs* ]] && CMD+=(--default-chat-template-kwargs "$THINK_DEFAULT")
fi
[[ -n "$WARMUP" ]] && CMD+=($WARMUP)
[[ -n "$OVERLAP" ]] && CMD+=($OVERLAP)
# _ENV_CUDA_GRAPH lets a caller A/B the graph-capture config from the env
# without editing the preset (e.g. test cuda-graph-ON on the DeltaNet+MoE
# hybrids whose presets default to --cuda-graph-backend-decode disabled). Empty/unset = preset.
[[ -n "${_ENV_CUDA_GRAPH:-}" ]] && CUDA_GRAPH="$_ENV_CUDA_GRAPH"
# v0.5.18 auto-enables "breakable" piecewise PREFILL cuda graphs for some archs
# (qwen36-dense resolved prefill.backend='breakable' with no flag, where v0.5.17
# resolved 'disabled'); capturing shapes up to 8192 tokens needs more than the
# ~3 GB left beside a 256K KV pool on 24 GB cards -> CUDA OOM at boot. Pin it
# off fleet-wide: single-user decode is the target and prefill graphs are a
# batch-prefill lever. PIECEWISE_GRAPH=1 re-enables for experiments.
# Spelling: v0.5.20 retired the deprecated aliases --disable-piecewise-cuda-graph
# and --cuda-graph-max-bs (argparse now reports the latter as ambiguous with
# --cuda-graph-max-bs-{decode,prefill}); the canonical --cuda-graph-backend-prefill
# disabled / --cuda-graph-max-bs-decode N parse to the identical namespace on
# v0.5.18 (verified for all 21 presets), so the rename is stack-neutral.
[[ "${PIECEWISE_GRAPH:-0}" != "1" ]] && CMD+=(--cuda-graph-backend-prefill disabled)
[[ -n "$CUDA_GRAPH" ]] && CMD+=($CUDA_GRAPH)
# EXTRA_ARGS lets callers append/override flags (e.g. --cuda-graph-backend-decode disabled,
# --enable-multimodal) without editing the script. Honor it from env.
# NB: presets APPEND to a caller-provided EXTRA_ARGS, so a caller flag that a
# preset also pins (e.g. --attention-backend) loses argparse last-wins. Use
# OVERRIDE_ARGS for those — it lands after everything.
# Under secure launch, strip the two env-governed flags that some presets bake
# into EXTRA_ARGS (e.g. the gemma multimodal presets add --trust-remote-code);
# the hardened launcher would refuse them on argv. Anything else protected that
# a CALLER passes (via EXTRA_ARGS/OVERRIDE_ARGS) is deliberately left in place
# so secure-launch refuses it loudly instead of being silently dropped.
if [[ "$SGLANG_SECURE_LAUNCH" == "1" ]]; then
    for _var in EXTRA_ARGS OVERRIDE_ARGS; do
        [[ -z "${!_var:-}" ]] && continue
        _filtered=()
        for _a in ${!_var}; do
            case "$_a" in
                --trust-remote-code|--enable-metrics) ;;
                *) _filtered+=("$_a") ;;
            esac
        done
        printf -v "$_var" '%s' "${_filtered[*]:-}"
    done
fi
[[ -n "${EXTRA_ARGS:-}" ]] && CMD+=(${EXTRA_ARGS})
[[ -n "${OVERRIDE_ARGS:-}" ]] && CMD+=(${OVERRIDE_ARGS})

# DRY_RUN=1: print the final argv (one arg per line) and exit without
# launching — lets tests and reviews diff the exact server command.
if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%s\n' "${CMD[@]}"
    exit 0
fi
exec "${CMD[@]}"
