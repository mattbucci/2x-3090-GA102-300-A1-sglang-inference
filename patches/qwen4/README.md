# Qwen4-35B-A3B on Ampere (sm_86)

Base: upstream SGLang PR 55182 head `b69214f35e` ("[Feat] Qwen4 day-0 support", one commit on main `d7fc792a84`,
2026-11-26), unmerged at the time of writing. v1.0.0 carries the `qwen4_exp` model class but not the `qwen4_moe`
alias, the qwen4 reasoning / tool parsers or the QSA fixes, so Qwen4 runs on its own tree like Inkling does:
worktree `/home/letsrtfm/sglang-qwen4` (from the v1.0.0 tree's object store, `git worktree add --detach … pr/55182`)
and env `sglang-qwen4` (a clone of `sglang-main-1129`, the same torch / flashinfer / triton pins, with the tree
installed editable). The preset `qwen4` selects both. Apply with
`git -C /home/letsrtfm/sglang-qwen4 apply patches/qwen4/0*.patch`. Tracking issue #45.

| Patch | What it does |
|---|---|
| 001 | The n-gram (PLE) table gather reads Qwen's FP8 E4M3 table through a Triton `float8e4nv` pointer, which Triton rejects below sm_89. The kernel now loads the bytes and decodes E4M3FN by hand: bit-exact against torch on all 254 finite codes (`tests/test_ple_fp8_gather.py`). |
| 002 | QSA decode attends the gathered top-k rows through FA2 (`flash_attn`, not installed) or else the vendored FA4 CuTe kernel, which fails to build for sm_8x (`unable to compute crd2idx`). Below sm_90 without FA2 the backend now takes the graph-safe Triton packed decode that ROCm already uses. The FA2 probe imports `flash_attn_varlen_func`: `flash-attn-4` installs a bare `flash_attn` namespace package. |
| 003 | Looped Qwen4 (`sliderforthewin/Looped-Qwen4-35B-A3B`, opt-in `QWEN4_LOOP=T`, `SGLANG_QWEN4_LOOP_PASSES` / `_CKPT`): `models/qwen4_loop.py` holds the workspace entry and cross-pass mixers (fp32, matched to a re-implementation of the trainer's `loop_math.py` to 7.6e-6). A config hook appends the extra passes as layer ids 40+ (KV, QSA and mamba pools size themselves); `expand_weights` loads them from the core and `after_quant_postprocess` (a loader hook) shares their large parameters with the stock core, byte-checked. The forward cuts the stack with `residual_batch.to_pp` / `attn_boundary.from_pp` where the adapter reads or rewrites the 4-stream state. Only `looped-qwen4-exp-v1` with zero LoRA B is accepted. `SGLANG_QWEN4_LOOP_DEBUG=skip_passes` runs the plumbing without the extra passes (the NLL control). Results: `benchmarks/qwen4-35b-a3b/looped-2026-12-05/`. |
| 004 | Split-K packed sparse decode on sm_8x: the Triton packed decode (002's route) reused the chunk-prefill kernel at q_len 1 with one CTA per (row, KV head), so at TP=2 a single CTA walked all 2048 selected tokens (133 us a layer inside a graph). `sparse_gqa_packed_decode_splitk_triton` gives each 128-token slice its own CTA and merges them with a log-sum-exp combine kernel: 20.5 us, bf16 parity (`tests/test_qsa_splitk_decode.py`). `SGLANG_QSA_SPLITK_DECODE=0` restores the chunk-prefill kernel; ROCm keeps it. |
| 005 | LoopCD-Hidden for 003, the card's "+ LoopCD" arms (opt-in `SGLANG_QWEN4_LOOP_CD_OMEGA`, 0.15 at T=3). After the last pass the coda reads h = m + ω (m − m_ref), RMS-matched back to m; `loop_cd_ref` (first / prev) and the RMS mode (per stream / per token) come from the adapter's `loop_config`. Elementwise on the 4-stream state, no decode cost. Matches the reference engine's `loop_guards.py` exactly (`tests/test_loopcd_hidden.py`). |

Launch-side (in `scripts/launch.sh`, not tree patches):
- `TILELANG_DEFAULT_TARGET=cuda`: the QSA indexer's TileLang kernels auto-detect their target with the HIP detector
  first, which answers `hip` whenever `/opt/rocm` exists (it does on this host) even under a CUDA torch; the first
  decode-graph capture then dies compiling an MFMA kernel (`N must be divisible by 16, but got 8`).
- `CUDA_HOME=/opt/cuda` and `CXX=/usr/bin/g++-15`: TileLang's nvcc call takes `-ccbin` from `$CXX`, and nvcc 13.2
  cannot parse the host's GCC 16 `<functional>` under TileLang's `-std=c++20`.
