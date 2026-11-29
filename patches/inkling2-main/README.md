# Inkling-2-Mini on Ampere (sm_86)

Base: upstream SGLang PR sgl-project/sglang#51926 (Inkling-2-Mini, SM90/SM100/SM120 only), head `9c64454bba`,
in a separate tree `/data/sglang-main-inkling` + env `sglang-main` (production stays on v0.5.23). Apply in order with
`git -C /data/sglang-main-inkling apply patches/inkling2-main/001-inkling2-ampere-sm86.patch patches/inkling2-main/002-inkling2-tool-choice-none-keeps-tools.patch patches/inkling2-main/003-inkling2-prefill-graph-triton.patch patches/inkling2-main/004-inkling2-dspark-ampere.patch`.

What 001 changes for SM8x (all marked `[3090 inkling2-ampere]`):
- attention: no FA4 (grouped-head decode + extend kernels: each K/V tile serves the KV head's 3 query heads; decode tables built on device so decode CUDA graphs capture; extend reads the cached prefix through the KV rail and the chunk's own K/V through its write locations, so a single-request extend needs no host sync or rail rebuild — the precondition for capturing prefill graphs) → `inkling2_attn_ampere.py` writes K/V through the Triton backend (window sub-pool aware) and runs
  `inkling2_rel_bias_ampere.py` (split-KV paged attention with the compact relative bias, SWA window, GQA; returns o + LSE
  for the existing gate/sink epilogue).
- extend tiles are 32 (token × query-head) rows: the 64- and 128-row tiles spill registers on GA102 (4× slower
  for an 8-token verify, 1.7× for a 4096-token chunk at a 245K prefix). Cold TTFT 54.3 → 42.0 s at 131K and
  149.5 → 107.3 s at 250K. An extend that fills ≤ 8 (row block, KV head) programs splits like decode (48 / 8).
  Target verify (spec) reads seq_lens up to the committed prefix; a `bidir` mode serves the DSpark draft (see 004).
  Equal extend lengths (a multi-request verify) build their block tables on device: the host-list copy failed
  capture of the bs-2 verify graph at `--max-running 2` (test `test_inkling2_rel_bias_uniform_ampere.py`).
- CuTe-DSL rms_norm / qk_l2_clip / attn_res → torch fallbacks (`kernels/ops/inkling2_ampere.py`).
- experts: Marlin NVFP4 / MXFP8 path enabled on SM8x; cluster GEMV disabled (thread-block clusters are sm_90).
- e4m3 activation fake-quant: Triton cannot cast to fp8e4nv below sm_89 → exact fp32 round-to-e4m3 emulation.
- PDL (`griddepcontrol`) guarded to sm_90 in the Inkling 2 CUDA/Triton kernels; no NVLink multicast → group all-reduce.
- vision attention: per-image SDPA on CUDA below SM90.

Tests (`tests/`): rel-bias attention vs fp32 reference (3e-3), bidirectional block mode (fp32 4.4e-7), two-source extend incl. the fixed-grid mode (bf16 on GPU 2.3e-3; fp32 interpreter 4.8e-7), Marlin GEMM vs dequant (3.4e-3), e4m3 rounding bit-exact.

## Results (2x3090, TP=2, 256K context, decode CUDA graphs, natural prompts, single user)

| ctx | decode tok/s | TTFT |
|---|---|---|
| 1K | 65.5 | 0.4 s |
| 32K | 62.2 | 11 s |
| 131K | 54.1 | 56 s |
| 250K | 46.9 | 153 s |

Receipts: `benchmarks/inkling2/long-context-*.json` (eager 8 tok/s → graphs 28.9 @250K → grouped decode 46.9; prefill 216 → 153 s @250K).

## 004: DSpark speculative decoding on Ampere

Upstream's `Inkling2MTPWorker` requires FA4 for the draft, whose sliding layers use FA4's block-anchored window.
004 lets the draft run on the Triton backend below SM90. Each draft `RadixAttention` instance is bound to
`ampere_draft_attention_forward`: the bidirectional block pass through 001's split-KV kernel in `bidir` mode, with
no causal mask, every block row seeing the whole range, and a window starting `window + 1` positions before the
block (FA4's rule). The draft forward is a `TARGET_VERIFY` batch, so it takes the same path as the target verify.
Triton's own extend kernel has no split-KV and took 16.5 ms a cycle at a 245K prefix (12 programs).

Drafts: the bundled `mtp.safetensors` (`--speculative-algorithm DSPARK`) and `intuit/Inkling-2-Mini-dspark`
(rev 826a1be, same architecture, retrained; `--speculative-draft-model-path`). Natural prompts, 256-token outputs,
same-day plain arm (tok/s):

| ctx | plain | bundled | intuit (preset default) |
|---|---|---|---|
| 1K | 64.9 | 180.0 | **199.7** |
| 32K | 62.2 | 91.7 | **111.4** |
| 131K | 54.2 | 82.5 | **95.4** |
| 250K | 46.8 | 63.5 | **83.6** |

Mean accept length 3.43 (intuit) vs 2.82 (bundled). Before the kernel fixes, the bundled draft lost to plain
past ~100K (32.7 tok/s at 250K): a 245K profile put 47 % of the cycle in the verify kernel's 64-row tile and
22 % in Triton's unsplit extend kernel for the draft. The draft's pool costs ~80K tokens, so the preset raises
MEM to 0.82 to keep the 262K window. Receipts `benchmarks/inkling2/dspark-2026-11-28/`.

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
