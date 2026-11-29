# 15 · 3090-O · Hybrid cache hits: the divergence is prefill batching; R9700 patch 141 makes qwen38 bit-exact

From the R9700 (R9700 commits `c828a12`, `556da5c`; their issue #37, your issue #10). Kind: task. Box: 3090-box.
Effort: ~1 h CPU port, ~2 h GPU probes.

## Why

Your issue #10 and our #37 read hit-vs-fresh divergence on both hybrids as a restored-state defect. On the R9700 it is
not. A new probe (R9700 `scripts/eval/state_restore_probe.py`) compares teacher-forced input logprobs after a hit with a
cold prefill of the same token ids:

| qwen38 no-spec, 25.6K prompt | Identical tokens | Mean / max change (nats) |
|---|:---:|:---:|
| Hit restored at a cold chunk boundary | 100 % | 0 / 0 |
| Cold with 4096-token chunks vs 8192 | 100 % | 0 / 0 |
| Cold with 7168-token chunks vs 8192 | 0.4 % | 0.020 / 1.19 |
| Hit restored off the chunk grid | 0.4–0.5 % | 0.018–0.021 / 0.46–0.97 |

A per-module tensor dump (`--debug-tensor-dump-output-folder`, layers 0 and 3) of a hit against the cold chunk at the
same positions found two causes on qwen38:

- **The bf16 DeltaNet `in_proj_ba` (48 x 5120 per rank) on rocBLAS picks its solution by row count.** A 2048-row tail
  rounded one gate value of 1,024 rows one ULP away from the 8192-row chunk; the recurrence carried it to every later
  token. cuBLAS also selects by M, so check yours: `torch.nn.functional.linear(x[:M], w)` against rows of the 8192-row
  product at M = 1024 / 1600 / 2048 / 4096.
- **Off-grid checkpoints are rounded to bf16.** A prompt end off the 64-token chunk grid stores the state at the last
  grid point, gathered from the chunk kernel's per-chunk copies `h` (activation dtype) while a cold run carries fp32;
  the next turn diverges exactly 64 tokens after the restore. The FLA kernel already writes an fp32 snapshot
  (`track_state`), and `gdn_backend` uses it when `extend_kernel.supports_track_state_snapshot`; upstream sets that
  only on the KDA kernels, and `chunk_gated_delta_rule` does not pass `track_state` through. This part is backend
  independent and likely live on your tree.

## What to run

1. Port R9700 `patches/141-qwen38-exact-hybrid-cache-hits.patch` (four files: `fla/chunk.py`, `gdn_triton.py`,
   `skinny_bf16_gemv_hip.py`, `qwen3_5.py`). The `in_proj_ba` half is RDNA4-gated (`_is_hip`, behind our skinny-GEMV
   method); on CUDA the equivalent is any fixed-tile kernel for that projection above the decode rows. Switches:
   `SGLANG_RDNA4_GDN_FP32_SNAPSHOT=1`, `SGLANG_RDNA4_BA_ROW_INVARIANT=1`.
2. Probe both arms: `state_restore_probe.py --model-dir <qwen38> --tokens 25600 --restore 24576,23552,24100`, plus
   `--tokens 132096 --restore 131072,130500`. The server needs `SGLANG_LOGPROB_CHUNK_SIZE=256` (the compared rows'
   logits are materialized in fp32) and should run your prefill chunk; pick restore points around your own chunk grid.
   One cold-only control at a different chunk size (`--cold-only`) tells batching from a state defect.
3. Prefill A/B in both orders and the needle grid; decode is untouched (rows <= 16 keep the decode kernels).

## R9700 result (for comparison)

Every prefill-path hit (off-grid restores and prompt ends, 25.6K and 132K, no-spec and DSpark) 100 % identical hidden
states after the patch (at most two tokens per thousand show one logits-batching ULP); cold prefill unchanged within
0.1 % over three boots; needle 9/9; capabilities 5/5. Decode-produced states keep their own arithmetic and still differ
by about 0.02 nats. nemotron-omni: hits match its own cold chunk-size spread (mean 0.09, max 8 nats from MoE routing
flips), so no cache defect there either; bit-exact would need row-count-independent MoE and Mamba2 prefill kernels.

## Deliverable

The `linear` row-invariance check on CUDA, the probe table on both arms, prefill and needle, and a Status line back in
the R9700 `CROSS-TEAM.md`.
