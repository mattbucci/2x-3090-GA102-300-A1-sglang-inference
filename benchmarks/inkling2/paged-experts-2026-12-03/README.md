# Paged experts on Inkling-2-Mini, one RTX 3090 (2026-12-03)

SGLang's `--enable-paged-experts` (LMSYS blog 2026-12-02) tried on Inkling-2-Mini in the Inkling tree
(`/home/letsrtfm/sglang-main-1129`, upstream main 884b0b9 + patches/inkling2-main/001-010, env `sglang-main-1129`).

**Verdict.** As shipped, the flag does nothing for Inkling: the server accepts it, logs nothing, and loads every
expert onto the GPU. A port limited to Inkling (one file, about 280 lines, active only with the flag) makes it work. With it,
Inkling-2-Mini serves its full 262K window on **one** 3090: the KV pool is 259K tokens at K = 96 of 128 experts
resident, against 115K for the unpaged model at TP=1. The cost is decode speed (60 / 60 / 52 / 46 tok/s at 1K / 32K / 131K / 250K)
and cold prefill (85 s at 131K, 202 s at 250K), because the experts that miss come over this card's PCIe Gen3 x8
link at 6.7 GB/s. At K = 120 (enough KV for a 147K window) paging costs nothing measurable: 79 / 73 / 63 tok/s, the
same as or faster than unpaged TP=1, and it serves the 131K point that unpaged TP=1 cannot fit. It does not replace the TP=2
preset (plain 118 / 113 / 99, DSpark 303 / 153 / 131 tok/s). What it buys is a single-GPU Inkling that leaves GPU 1
free: K ≈ 120 for windows up to about 147K, K = 96 for 262K. Paging cannot be combined with TP=2 or DSpark (refused at
startup).

## 1. What Inkling needed (findings before any code)

| question | answer |
|---|---|
| Does `Inkling2Experts` go through `FusedMoE`? | No. Paged experts hooks in only at `FusedMoE` (`fused_moe_triton/layer.py` → `make_for_layer`) and wraps a `FusedMoEMethodBase`. `Inkling2Experts` is a plain `nn.Module` with its own params, loader and kernels; nothing calls into the paged package. |
| Formats in `formats.py` | Every format is picked by `isinstance` on a FusedMoE quant method (`ModelOptNvFp4FusedMoEMethod`, `GPTQMarlinMoEMethod`, `Mxfp4MoEMethod`, ...). Inkling's `inkling2` quant config has none. Its MXFP8 experts (e4m3 + e8m0 scales per 32) have no format at all; ModelOpt NVFP4 has one, but only behind FusedMoE. |
| Inkling expert tensors | 24 MoE layers × 128 experts, top-8. Layers 0-19 NVFP4: w13 `[128, 2304, 1152]` u8 + e4m3 block scales `[128, 2304, 144]`, w2 `[128, 2304, 576]` + `[128, 2304, 72]`, per-expert fp32 `amax`, one outer denominator. Layers 20-23 MXFP8: w13 `[128, 2304, 2304]` e4m3 + e8m0 `[128, 2304, 72]`, w2 likewise. **One tensor per layer holds all 128 experts.** Upstream's deferred loads and disk tier both need one tensor per expert, so they cannot apply. |
| Bytes | Checkpoint experts 15.67 GB of 19.5 GB. After the Marlin repack: 4.45 MB per NVFP4 expert, 8.47 MB per MXFP8 expert (bf16 Marlin scales), so one more resident expert in every layer costs 123 MB of VRAM. The whole host store is 14.64 GiB pinned. |
| Ampere expert path | Patch 001 runs both precisions through Inkling's own Marlin wrapper (`inkling2_marlin_sm90.gemm`, weight-only dequant, BF16 MMA) on per-expert stacked Marlin tensors. Rows outside `[start, start + num_local)` are masked, the same masking expert parallelism uses. **That masking is the hook:** a paged wave runs as an EP "rank" whose local experts are the K slots. |
| Loop (layers 6-17 × 3) | Each token makes 48 MoE calls across 24 modules. The core layers' tables see three different hidden states per token, and each call is one LRU step on that layer's own table. Upstream's pre-copy predicts the next layer's experts with that layer's softmax router, and Inkling breaks both of its assumptions. The router is biased (`route_topk` with a gate bias). And `precopy.install` walks `model.layers` in order, but the next MoE call after layer 17 in pass 1 is layer 6 in pass 2. So pre-copy is not ported. |

**Cheapest try first** (`boot1`, `scripts/launch.sh inkling2-mini --tp 1` + `--enable-paged-experts`, preset MEM 0.80, 32K).
The flag was accepted silently: no paged-experts log line, `Load weight end ... mem usage=18.47 GB` (every expert on the GPU), then
`RuntimeError: Not enough GPU memory for hybrid (mamba/linear-attention) state cache ... total_rest_memory=-0.11 GB`.
The same unpaged model **does** fit one card at MEM 0.93, with a pool of 115,091 tokens (`boot2`). That is a single-GPU baseline nobody had measured.

A second blocker sits upstream on this env: `store.pinned_host` calls `os.memfd_create`, which this conda Python 3.12.16
does not have (`AttributeError`, `boot3a`). Upstream paged experts would fail on this env for any model.

## 2. What was built (`paged-experts-inkling.diff`, applies with `patch -p1` in the tree; backup in `tree-backups/`)

The only file touched is `python/sglang/srt/models/inkling_common/inkling2_moe.py`. Everything is active only with `--enable-paged-experts`:

- `_paged_experts_resident` refuses TP or EP above 1, speculative decoding, the disk tier, `auto`, and K outside [top_k, E].
- Expert weights and scales are created on the CPU, so loading fills host RAM instead of VRAM. After loading, `_build_paged`
  repacks 8 experts at a time on the GPU with the existing Marlin repack (repack is per expert, so the bytes are identical) into a
  pinned host store. It uses upstream's `HostExpertStore`, with a `cudaHostRegister`-in-place allocator when `os.memfd_create`
  is missing. It then puts K-slot GPU tables in place of the Marlin tensors.
- Steps with ≤ K routed entries (decode up to K/8 requests, prefill graphs up to K/8 tokens) take the device path: upstream's
  `paged_experts_decide` (LRU decided on the GPU) plus `HostExpertStore.gather` (copies in the missing experts from host memory through UVA).
  Both can be captured, so decode CUDA graphs stay on.
- Larger steps take the host path: upstream's `LRUPolicy` and `plan_waves`, synced with the device state the way upstream's
  `EagerExecutor` does it, plus `page_in`.
- A wave runs Inkling's own Marlin GEMM, swiglu fake-quant and second GEMM on slot ids (start 0, num_local K;
  per-slot `w13_amax` gathered by slot). Its rows are merged into one buffer. The combine (`source_partial` plus the existing
  all-reduce code, factored out as `_source_combine`) then runs once over all rows with the original expert ids, so splitting a
  step into waves does not change its arithmetic.
- `SGLANG_INKLING2_PAGED_STATS=1` (off by default) counts page-ins.

Not ported: `auto` sizing (upstream's `ExpertSlotSizing` only sees FusedMoE layers), the disk tier, pre-copy, multi-GPU.

## 3. Results, one RTX 3090 (TP=1, fp8_e5m2 KV, MEM 0.93, plain decode, prefill graphs `1 2 4 8`)

`bench_long_context.py --prompt-source natural --output-tokens 256`, flushed per point. Each run follows a warm-up pass,
because a first pass on a fresh shape includes Triton JIT (`bench-paged-k96.json` and `bench-unpaged-tp1.json` are such
first passes: 4.8 s and 3.9 s TTFT at 1K). The "131K" point is 134,095 actual tokens and "250K" is 249,788, both server-side.
Decode is in tok/s; TTFT is cold.

| config | GPU weights | KV pool | decode 1K / 32K / 131K | TTFT 1K / 32K / 131K |
|---|---|---|---|---|
| unpaged TP=1 (original tree) | 18.47 GB | 115,091 | 76.4 / 72.4 / — (65.3 @ 99.7K, 64.0 @ 114.8K) | 0.35 / 8.4 s / — (35.0 s @ 99.7K) |
| paged K=128 (all resident, stats on) | 18.41 GB | 117,276 | 74.4 / 70.4 / — | 0.40 / 8.5 s / — |
| **paged K=120**, ctx 147K | 17.61 GB | 148,999 | **79.2 / 72.7 / 63.1** | 0.46 / 9.7 / 63.2 s |
| **paged K=96**, ctx 262K | 14.84 GB | 259,156 | **59.7 / 59.8 / 52.2**; 46.4 @ 249.8K | 1.19 / 15.9 / 84.9 s; 201.8 s @ 249.8K |
| paged K=96, chunk 8192, MEM 0.90 | 14.84 GB | 231,637 | 59.4 / 59.4 / 51.9 | 1.21 / 12.3 / 69.7 s |
| paged K=64, ctx 262K | 11.05 GB | 409,709 | 34.1 / 39.5 / 33.8 | 2.38 / 24.6 / 120.9 s |
| *TP=2 shipped, plain (given, not re-measured)* | 2 GPUs | 678,467 | 118 / 113 / 99 (84.8 @ 250K) | — (preset: 81 s @ 250K) |
| *TP=2 shipped, DSpark (given)* | 2 GPUs | | 303 / 153 / 131 | |

- **Context per K:** K=96 is about what `auto` would choose for 262K. The pool is 98.9 % of 262,144; K=95, or reclaiming the
  0.59 GB Mamba pool sized for 253 slots at `--max-running-requests 1`, would reach it (not tried). K=120 is the `auto`
  equivalent for about a 147K window. Each slot below 128 gives about 4.4K tokens of fp8 KV.
- **Page-ins per MoE call** (stats, cumulative over warm-up and sweep). Decode: K=128 0, K=120 0.024 (about 1 expert per token),
  K=96 0.166 (about 8 per token, including the high-miss tokens right after each prefill), K=64 0.55 (about 26 per token).
  Prefill (host path): K=120 5.2, K=96 24.9, K=64 55.5 experts per call.
- **Why prefill is slow:** GPU 0 links at PCIe Gen3 x8, and pinned H2D measures 6.7 GB/s (1 GiB and 4.5 MB copies alike). At K=96 a
  prefill chunk pages up to about 25 experts per call (measured at chunk 8192) × 48 calls × ~4.8 MB ≈ 5.8 GB, which is about
  0.9 s per chunk. That matches the measured overhead at chunk 4096 (32K: +7.5 s over 8 chunks). Larger chunks pay the page-ins fewer times: chunk 8192 took 131K from 85 to 70 s,
  but it OOMs at MEM 0.93 and needs 0.90, which costs 27K tokens of pool.
- **Overhead without misses:** K=128 decodes 2.6 % slower than unpaged (decide, gather and amax-gather kernels on all 48
  calls). K=120 decodes *faster* than unpaged at 1K (79.2 vs 76.4, reproduced on two boots, and unpaged reproduced 76.4 on two
  trees). The likely cause is the Marlin route grid, which scales with the expert count (E + cdiv(rows, block) blocks), but
  that was not profiled.
- **Host RAM:** the pinned store is 14.64 GiB (20 × 0.53 + 4 × 1.01 GiB). The scheduler's RSS was 17.8 GiB while serving the
  250K point. During load the raw experts first fill 15.7 GB of pageable RAM and are freed layer by layer as the store fills.
  Load plus repack takes 23.5 s, against 9 s unpaged.

## 4. Correctness

`greedy8.py`: 8 short chat prompts, greedy, 96 tokens, per-token logprobs (`raw/greedy8-comparisons.txt`).

| comparison | identical texts | max abs logprob difference |
|---|---|---|
| unpaged TP=1, run twice | 8/8 | 0.0 |
| **paged K=128 vs unpaged TP=1** | 8/8 | **0.0** (the port's arithmetic is exact) |
| paged K=96 vs unpaged TP=1 (two boots) | 8/8, 8/8 | 0.053, 0.039 |
| TP=2 plain vs unpaged TP=1 (reference path noise) | 0/8 (diverge at tokens 4-69) | 0.446 before divergence |
| no-flag patched vs original tree, TP=1 and TP=2 plain | 8/8, 8/8 | 0.0, 0.0 (inert) |

At K < 128 the slot order differs from expert order and steps split into waves. That changes the Marlin kernel's reduction
partition, which upstream's docs also report for Marlin. The difference is a tenth of the TP=2-vs-TP=1 path difference this
model already shows (see `decode-vs-prefill-2026-11-30/README.md`).
`validate_capabilities.py` on K=96 scores 4/5: basic, tool_call, thinking and vision pass. Video fails with
`unsupported content part type: 'video_url'`, which is the same pre-existing refusal on every Inkling server (multi-slot-prefill-graphs-2026-12-02).
Refusals checked: TP=2 + flag, `auto`, and DSpark + flag each fail at startup with a "Paged experts (Inkling 2): ..." message
(`raw/boot-summaries.txt`, boots 15-17).

## 5. Use (`scripts/launch.sh` not edited; the change it would need)

A one-GPU variant, e.g. `inkling2-mini-1gpu`, would use: `CUDA_VISIBLE_DEVICES=<one GPU>`, `--tp 1`, `SPEC_DECODE` forced to 0,
`MEM 0.93`, `--enable-paged-experts --paged-experts-num-resident 96` (262K window) or `120` with `--context-length 147456`
(fastest), and `--cuda-graph-bs-prefill 1 2 4 8`. Prefill graphs must stay at ≤ K/8 tokens, because a captured step must fit one
wave. Today's run used `CUDA_VISIBLE_DEVICES=0 SPEC_DECODE=0 OVERRIDE_ARGS="--enable-paged-experts
--paged-experts-num-resident 96 --cuda-graph-bs-prefill 1 2 4 8" scripts/launch.sh inkling2-mini --tp 1 --context-length 262144 --mem-fraction 0.93`.

## 6. Not verified

- Long-context quality on the paged path (no needle or haystack probe at 131K / 250K); only 8 short greedy prompts and the caps probe were run.
- Batches above one request. Decode graphs are captured at bs 1 only, and the host path for larger decode batches did not run.
- Two independent instances, one per GPU. Each pins 14.6 GiB, and 62 GB total RAM looks feasible with staggered boots, but this was not tried.
- `--max-mamba-cache-size` to reach a true 262,144-token pool at K=96, chunk 16384, and K between 96 and 120.
- Why K=120 decodes faster than unpaged (not profiled). The TP=2 numbers in the table are the ones given, not re-measured
  today; the patched TP=2 path was checked for identical greedy output only, not for speed.
- `bench_long_context.py` labels every JSON "2x RTX 3090 TP=2" (a fixed string); these runs are TP=1 on GPU 0.

## Files

`paged-experts-inkling.diff`, `tree-backups/` (original file, SHA256SUMS), `greedy8.py`, and `raw/`: bench JSONs, greedy outputs and
comparisons, the caps probe, and boot summaries (key log lines, secrets filtered). Full server logs are in `/var/tmp/ink-paged-1203/`.
