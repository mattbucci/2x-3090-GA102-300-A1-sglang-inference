# Inkling-2-Mini on Ampere (sm_86)

Base: upstream SGLang PR sgl-project/sglang#51926 (Inkling-2-Mini, SM90/SM100/SM120 only), head `9c64454bba`,
in a separate tree `/data/sglang-main-inkling` + env `sglang-main` (production stays on v0.5.23). Apply in order with
`git -C /data/sglang-main-inkling apply patches/inkling2-main/001-inkling2-ampere-sm86.patch patches/inkling2-main/002-inkling2-tool-choice-none-keeps-tools.patch patches/inkling2-main/003-inkling2-prefill-graph-triton.patch`.

What 001 changes for SM8x (all marked `[3090 inkling2-ampere]`):
- attention: no FA4 (grouped-head decode + extend kernels: each K/V tile serves the KV head's 3 query heads; decode tables built on device so decode CUDA graphs capture; extend reads the cached prefix through the KV rail and the chunk's own K/V through its write locations, so a single-request extend needs no host sync or rail rebuild — the precondition for capturing prefill graphs) → `inkling2_attn_ampere.py` writes K/V through the Triton backend (window sub-pool aware) and runs
  `inkling2_rel_bias_ampere.py` (split-KV paged attention with the compact relative bias, SWA window, GQA; returns o + LSE
  for the existing gate/sink epilogue).
- CuTe-DSL rms_norm / qk_l2_clip / attn_res → torch fallbacks (`kernels/ops/inkling2_ampere.py`).
- experts: Marlin NVFP4 / MXFP8 path enabled on SM8x; cluster GEMV disabled (thread-block clusters are sm_90).
- e4m3 activation fake-quant: Triton cannot cast to fp8e4nv below sm_89 → exact fp32 round-to-e4m3 emulation.
- PDL (`griddepcontrol`) guarded to sm_90 in the Inkling 2 CUDA/Triton kernels; no NVLink multicast → group all-reduce.
- vision attention: per-image SDPA on CUDA below SM90.

Tests (`tests/`): rel-bias attention vs fp32 reference (3e-3), two-source extend incl. the fixed-grid mode (bf16 on GPU 2.3e-3; fp32 interpreter 4.8e-7), Marlin GEMM vs dequant (3.4e-3), e4m3 rounding bit-exact.

## Results (2x3090, TP=2, 256K context, decode CUDA graphs, natural prompts, single user)

| ctx | decode tok/s | TTFT |
|---|---|---|
| 1K | 65.5 | 0.4 s |
| 32K | 62.2 | 11 s |
| 131K | 54.1 | 56 s |
| 250K | 46.9 | 153 s |

Receipts: `benchmarks/inkling2/long-context-*.json` (eager 8 tok/s → graphs 28.9 @250K → grouped decode 46.9; prefill 216 → 153 s @250K).

## 003: prefill CUDA graphs on the Triton backend

Upstream's full prefill graph (Inkling's default) plans its metadata only on fa3/fa4; on Triton the graph path
raised `Invalid forward mode: EXTEND`. 003 adds the EXTEND branch for one request: `qo_indptr` over the real
extend length (a bucket's padded rows fall outside it), read rails over the cached prefix, as the eager extend
builds them. The prefill graph gets its own index and window write-id buffers, because prefill captures before
decode and the decode runner's `init_cuda_graph_state` reallocates the shared ones afterwards. The hybrid
wrapper forwards `init_prefill_cuda_graph_state`. 001's two-source extend makes the attention itself
graph-safe (no host sync). Preset: `--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64
128 256 --cuda-graph-max-bs-prefill 1` (capture 11.7 s, 0.56 GB).

Chat-shape follow-up first token (`measure_extend_cost_inkling.py`, cache hit verified in every cell), eager →
graph: +1 token 194 → 84 ms at 10.5K, 198 → 94 at 31.5K, 209 → 116 at 63K; +64 tokens 191 → 109, 201 → 125,
220 → 146 ms. Decode unchanged (15.7–17.0 ms/token). Greedy chat byte-identical to the eager boot. Receipt
`benchmarks/session-endurance/turn-tax-chat-inkling2-mini-prefillgraph-2026-11-28.json`.

## 002: `tool_choice: "none"` keeps the tools (R9700 patch 140, experiment 3090-N)

R9700 patch 140's four files (no-call structural tag on the Inkling detector, hook on `BaseFormatDetector`, the
serving_chat hunk re-anchored after upstream's Kimi K3 grammar flag, unit test), plus one change this tree needs:
upstream main's Inkling renderer drops tools for `none` a second time (`_tools_for_choice`), so the Inkling
encoding adapter renders tools that serving passes under `none` as an automatic turn. oh-my-pi compaction at
156K: 0 cached / 69.9 s first token (upstream) -> 156,032 cached / 0.46 s; handoffs 8/8 structured at 94K and
156K in every arm on this session; capabilities 4/4. A request only a tool can answer, under `none`, loops instead
of leaking call fragments. Receipt `benchmarks/inkling2/tool-choice-none-handoff-ab-2026-11-28.json`.
