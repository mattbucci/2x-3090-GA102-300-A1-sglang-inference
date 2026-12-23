# Inkling-2-Mini on Ampere (sm_86)

Base: upstream SGLang main `884b0b9` (2026-11-29), which carries Inkling-2-Mini natively (SM90/SM100/SM120 only).
Worktree `/home/letsrtfm/sglang-main-1129` + env `sglang-main-1129` (`/data` is nearly full; `pip install -e` builds
upstream's Rust extensions, about 9 min); the preset picks it through `INKLING_ENV`. The previous base (PR #51926 head
`9c64454bba`, `/data/sglang-main-inkling`, env `sglang-main`) stays as the rollback. Apply in order with
`git -C /home/letsrtfm/sglang-main-1129 apply patches/inkling2-main/0*.patch`.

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
- CuTe-DSL rms_norm / qk_l2_clip / attn_res → one Triton launch each (`kernels/ops/inkling2_ampere.py`; the torch
  versions stay as the reference and as the fallback, `SGLANG_INKLING2_AMPERE_TRITON=0`). As torch ops they were
  9 to 25 small kernels per call: a plain decode step ran 6,489 kernels, 11.6 of its 15.9 ms in launches under 6 us.
  With the Triton kernels: 2,165 kernels, 9.4 ms. Test `test_inkling2_ampere_triton.py` (261 cases vs torch, 115
  bit-exact, the rest at most one bf16 rounding step).
- fused prologue: decode and the DSpark target verify run upstream's one-kernel `_decode_prologue` (K/V short
  convs, tau, the three clips, V norm, rel-logits projection) in place of about 10 launches
  (`SGLANG_INKLING2_AMPERE_FUSED_PROLOGUE`: `0` off, `decode` decode only). The rail metadata is computed once per
  forward and the block tables are cached. Plain step 2,165 -> 1,497 kernels; a verify cycle 15.4 / 16.9 / 20.1 /
  24.6 -> 14.8 / 16.0 / 19.5 / 23.9 ms at 1K / 32K / 131K / 250K.
- deep tile: one request reading a whole prefix on a global layer (a decode step, a spec-verify block) uses 128-key
  tiles over 96 splits instead of 64 x 48. One layer visit over 250K keys: decode 0.83 -> 0.68 ms, 8-token verify
  0.98 -> 0.75 ms (690-750 GB/s of KV read); with fp8 e5m2 KV, the preset default, 0.51 -> 0.44 and 1.09 -> 0.62
  ms (`SGLANG_INKLING2_AMPERE_DEEP_TILE`: `0` off, `bf16` not with fp8 KV).
- long-extend tile and int32 slot tables: a prefill chunk reading the whole prefix on a global layer uses 128-key
  tiles with 3 stages (64 rows / 8 warps on bf16 KV, 32 rows / 4 warps on fp8), and the extend kernels get the slot
  tables as int32 (cast once per forward; with the pool's int64 tables the tile gives its gain back). Cold TTFT on
  fp8 KV 5.7 / 37.9 / 103.6 -> 5.3 / 31.5 / 80.8 s at 32K / 131K / 250K; DSpark cycle 22.0 -> 20.3 ms at 250K
  (`SGLANG_INKLING2_AMPERE_LONG_EXTEND_TILE=0` restores the 32-row x 64-key tile).
- experts: Marlin NVFP4 / MXFP8 path enabled on SM8x; cluster GEMV disabled (thread-block clusters are sm_90).
- e4m3 activation fake-quant: Triton cannot cast to fp8e4nv below sm_89 → exact fp32 round-to-e4m3 emulation.
- PDL (`griddepcontrol`) guarded to sm_90 in the Inkling 2 CUDA/Triton kernels (upstream now guards `inkling2_route.py`
  itself); no NVLink multicast → group all-reduce.
- vision attention: per-image SDPA on CUDA below SM90.

Tests (`tests/`): rel-bias attention vs fp32 reference (3e-3), bidirectional block mode (fp32 4.4e-7), two-source extend incl. the fixed-grid mode (bf16 on GPU 2.3e-3; fp32 interpreter 4.8e-7), multi-request verify with device tables incl. bs-2 graph capture (1.3e-3), the long-extend tile vs fp32 with int64 tables (1.0e-3), the Triton norm / clip / attention-residual kernels vs torch (3.8e-3), Marlin GEMM vs dequant (3.4e-3), e4m3 rounding bit-exact.

## Results (2x3090, TP=2, 256K context, natural prompts, single user, 2026-11-29)

| ctx | plain, torch fallbacks | plain | DSpark (intuit draft, preset default) | cold TTFT, torch → Triton |
|---|---|---|---|---|
| 1K | 64.9 | **118.4** | **302.6** | 0.29 → 0.21 s |
| 32K | 61.6 | **113.0** | **153.0** | 7.2 → 5.3 s |
| 131K | 53.8 | **98.5** | **130.9** | 42.4 → 31.5 s |
| 250K | 46.6 | **85.1** | **114.7** | 108.4 → 80.8 s |

fp8 e5m2 KV (the preset default); with bf16 KV (`KV_DTYPE=auto`) 120.0 / 111.5 / 91.2 / 75.0 plain, 308.7 / 155.4 /
134.6 / 99.4 with DSpark, cold TTFT 94 s at 250K.

A DSpark point is one 256-token sample: its tok/s moves about 10 % with the accepted path, so compare builds on the
cycle time.

Receipts: `benchmarks/inkling2/upstream-main-2026-11-29/`. Earlier: `benchmarks/inkling2/long-context-*.json` (eager 8
tok/s → graphs 28.9 @250K → grouped decode 46.9).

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
graph-safe (no host sync). On upstream main the buffer width is `max_kv_len` (upstream #53249 renamed
`max_context_len`). Preset: `--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64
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

## 005: DSpark no-draft tier by batch size (R9700 patch 146)

Opt-in through `SGLANG_RDNA4_DSPARK_ADAPTIVE` (an adaptive config, inline JSON or a path, whose candidate steps are
gamma or 0). Batch sizes whose slot selects 0 skip the draft and verify only the bonus token through width-1 graphs,
then feed the draft context, so drafting resumes on current state. Four changes for upstream main:
- the width-1 graphs capture without upstream's static verify-epilogue tail hook (gamma + 1 wide);
- no `prepare_mamba_track_for_verify` (not imported upstream; upstream's DSpark verify does not call it);
- `run_non_compact` takes no `sampling_info`;
- batches whose verify logits upstream adjusts (`VerifyRoute.adjusts_logits`) keep drafting, since the no-draft
  step samples raw logits.

On GA102 the tier pays from 24 requests: DSpark beats plain through 12 and ties at 16, the tier from 5 costs 20 to
25 % at 6 to 8 requests, and from 24 it gives 752 against DSpark's 652 tok/s at 24 (plain 799). T=1 distributions
over 1,000 samples match plain (largest chi2 6.4 against 21.0). Receipt
`benchmarks/inkling2/upstream-main-2026-11-29/concurrency-no-draft-tier.json`.


## 006: a prefill with NaN logits is aborted and not cached (R9700 patch 151)

Upstream sanitizes a NaN row, samples from it and inserts the state into the prefix cache; on R9700 one cold prefill
in about 1,100 came back all-NaN and the cached state then served 440 later rows. `ModelRunner.sample` flags the row
before sampling, the scheduler ends the request with a 500 ("Prefill returned non-finite logits; retry the request")
and skips the insert. On by default; `SGLANG_RDNA4_PREFILL_NAN_GUARD=0` restores upstream,
`SGLANG_RDNA4_PREFILL_NAN_INJECT=N` poisons the Nth prefill sample for the gate. Their three hunks re-anchored on
upstream main (the result processor reads `still_in_batch_rows` here). Gate with an injected NaN
(`scripts/eval/prefill_nan_guard_probe.py`, their probe): DSpark and plain with the guard fail exactly the poisoned
request, its repeat runs cold (0 of 869 tokens cached) and succeeds, the other nine repeats hit the cache; with the
guard off nothing fails and the broken prefill is served from the cache (832 of 869). No NaN warning in 79 server
logs / 16,600 prefill batches on this rig so far. Receipt `benchmarks/inkling2/prefill-nan-guard-2026-11-30/`.

## 007: DSpark verify widths 0..gamma and a cost-aware policy (R9700 patch 148)

Incremental on 005. Adaptive candidate steps may be any 0..gamma; each narrower width gets its own target-verify graph
set and executor (capturing only its own batch sizes, R9700's #46 fix, which 005's override did not achieve on this
base), `_forward_decode_narrow` drafts the full block and verifies its first k tokens, `on_verify_complete_cpu` feeds
the per-slot controller, and `"policy": "cost"` selects `CostAwareStepSlot`. 005's four deviations hold for every
width; upstream main needed five more: `accept_and_finalize` takes a route, the truncated draft block forwards
`vocab_shard` / `noise`, `decode.bs` is narrowed only for a non-empty list, sampling-mask batches keep full width above
width 1, and the narrow path commits hidden states inside the draft context. Unset, the hot path is one `None` check.
On GA102 a narrower verify trades cycle time for tokens a cycle about evenly at depth and loses at short context, so
it stays opt-in (`benchmarks/inkling2/dspark-verify-widths-2026-11-30/`). CPU tests `tests/test_port148.py`,
`tests/test_width.py`.

One-token verify tile (in 001, the Ampere equivalent of R9700 patch 147): a batch of one-token extends uses the decode
kernel's 16-row tile; 24 requests on the no-draft tier 1,071 -> 1,096 tok/s with short prompts and 788 -> 887 with 11K
tokens of context each (`benchmarks/inkling2/dspark-verify-widths-2026-11-30/`).

**008 `inkling2-loopcd`** — LoopCD (arXiv:2610.02185), ports of R9700 patches 149 (logit guide against the first
loop pass, reference visits of the coda with their own caches), 150 (lazy reference visits) and 153 (hidden mode,
fixed strength, plausibility cutoff, per-request strength), plus one option of ours. Everything is off without
`SGLANG_RDNA4_INKLING_LOOPCD=1`: `_STRENGTH` (0.5 logit / 0.25 hidden), `_GUIDE_THINKING=1`, `_LAZY=1`,
`_MODE=hidden` (contrast of the loop state ahead of the coda: no reference visits, stock cache layout),
`_ADAPTIVE=0`, `_ALPHA=x`, request `custom_params {"loopcd_strength": x}`, `_DEBUG=reference|one_pass`, and
`_GATE=disagree` (ours: guide a row only where the first pass's top token differs from the final pass's). Port
deviations: `benchmarks/inkling2/loopcd-hidden-2026-12-01/PORT-NOTES.md`; CPU test
`scripts/eval/test_inkling2_loopcd_options.py`. Measured on GA102 and not a default: the logit guide costs 10 % of
the pool and loses on code tokens, the gate and the hidden mode are neutral, the hidden mode is free
(`benchmarks/quality/loopcd-swebench-batches-2026-11-30.md`, `benchmarks/inkling2/loopcd-hidden-2026-12-01/`).

**009 `dspark-verify-nan-probe`** — `SGLANG_RDNA4_VERIFY_NAN_PROBE=1` logs a DSpark verify whose rows hold NaN
(006 guards prefill rows only); the flag is read at the top of the next step. Opt-in: 2-3 % of decode
(`benchmarks/inkling2/verify-nan-probe-2026-11-30/`). `SGLANG_RDNA4_VERIFY_NAN_INJECT=N` is its test.

**010 `inkling2-prefill-graphs-multi-request`** — prefill graphs at team size (issue #37). `INKLING_TEAM=32` now
captures 003's small-extend graphs for one request slot (`INKLING_TEAM_PREFILL_GRAPH=1`, default; `0` = none, the
old behaviour): a follow-up turn's first token 109 / 110 / 126 -> 43 / 29 / 42 ms for one new token at 10K / 32K /
131K, 0.48 GB a rank, pool and fan-out throughput unchanged. `2..8` slots use this patch's device-built block tables
(`SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1`): 16 concurrent follow-ups 286 -> 233 ms, opt-in — in the recorded
fan-out logs every small prefill batch held one request. A graph pads an extend to its bucket, so padded extends are
not bit-identical to the eager path (up to 0.10 TV; the one-slot preset has always had this); each path is
deterministic (`benchmarks/inkling2/multi-slot-prefill-graphs-2026-12-02/`).

**011 `inkling2-paged-experts`** — upstream's paged experts ported to `Inkling2Experts` (flag-gated, one GPU only):
Inkling-2-Mini on a single 3090. K=120 resident experts, 147K window, decode 79 / 73 / 63 tok/s at 1K / 32K / 131K;
K=96, full 262K window, 60 / 60 / 52 (46 at 250K), cold TTFT 85 s at 131K (GPU 0 sits on PCIe Gen3 x8, 6.7 GB/s).
Unpaged TP=1 fits too, with a 115K pool (76 / 72 tok/s). Not a replacement for the TP=2 preset; it frees GPU 1.
Not checked: needle at depth on the paged path, batches above one, two instances (`benchmarks/inkling2/paged-experts-2026-12-03/`).

**012 `release-stripped-after-retract`** — production crash of 2026-12-22 (`pool memory leak detected`, server exit).
With `--strip-thinking-cache` a finished request reports only its prompt as its own. A request retracted when the KV
pool filled prefills its output again, so the prefix tree owns part of that output too; the release then freed
`[prompt, tree-owned prefix)` a second time (1,459 slots in the crash, 464 in the repro). Two requests can then share
slots until the next idle check stops the server. The release now starts at the tree-owned prefix. Forced retractions
(`SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=150`, busy memory checks on): 56 retractions, 58 of 58 requests;
without the patch the check fails after 2. The v1.0.1 fleet tree has the same code, but no preset there sets the flag.
