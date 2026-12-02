# gemma4-31b: can the full-attention reads derive V from K? Feasibility study (2026-12-02)

Measure-before-building study. Nothing was built into the serving tree (`/data/sglang-rebase-v0523` was only
read and imported), `scripts/launch.sh` is untouched, nothing is committed. One RTX 3090 for the kernel bench,
both for one boot of the shipped preset with a read-only capture hook on `PYTHONPATH`.

## Verdict: no-go

**The claim is true, the derived V is numerically as good as the stored one, and there is no time to win.**

- **The redundancy is real** (code, checkpoint and live pool bytes agree): on the 10 full-attention layers
  K = c x V on 384 of the 512 head dims before the e5m2 cast, and c is not a per-dim vector but **one scalar per
  layer, 0.0601-0.0654** (exactly 2^-4 on layer 29). No small weights, no sign flips: the divide amplifies nothing.
- **Error class: the cache's own.** Against the bf16 V, the V derived from the K bytes is off by 5.3 % RMS per
  element and the stored e5m2 V is off by 5.3 %; attention outputs for real queries are off by a median
  0.7-1.8 % with either. It is a different draw of the same rounding noise (bit-identical only on layer 29), so
  greedy text would change.
- **Headroom: 6.4 % of the verify read, below the 10 % bar.** At the captured verify shape (240,763 keys) stage 1
  takes 1207 us; with every V byte gone and P.V fed from the K rows instead it takes 1129 us (-78 us). The
  kernel is compute-bound: QK + softmax is 53 % of it, the P.V dot 42 %, V's memory traffic 5 %.
- **No prototype realizes even that.** Every correct hybrid (all of K, 128 dims of V, one multiply by 1/c) is
  **47-106 % slower** than the shipped kernel, or does not compile at the shipped tile: K cannot be the operand of
  both tensor-core dots without sitting in shared memory twice (131 KB against a 99 KB limit).
- **Per MTP cycle at 258K (today 33.9 ms):** ceiling 33.1 ms (-0.84 ms, -2.5 %) if a kernel reached the whole
  bound; the best compiling prototype would make it about 40 ms. The draft's reads are top-pages now: at most
  0.09 ms more.

What is left of the idea is not time but memory (see "Side observations"): the 384 stored V dims of the
global layers are 2.2 GB a card. Not measured here.

## 1. Is the claim true?

### Code (serving tree, read only)

| step | where | what it does |
|---|---|---|
| projection | `gemma4_mm.py` / `gemma4_causal.py` `load_weights`, `should_dup_k_to_v` | full-attention layers have no `v_proj` in the checkpoint (150 `v_proj` tensors = 50 sliding layers; 180 `k_proj`); every `k_proj.*` tensor (qweight, qzeros, scales) is loaded into both the K and the V shard of the fused `qkv_proj` |
| norm | `Gemma4Attention.forward` -> `gemma_qkv_rmsnorm` (`kernels/ops/layernorm/gemma4_fused_ops.py`) | one kernel, same code for K and V: `x * rsqrt(mean(x^2) + eps)` in fp32, eps 1e-6 for both (`rms_norm_eps`); K is then multiplied by `k_norm.weight`, V by nothing (`v_norm`: `with_scale=False`); both stored bf16 |
| RoPE | `Gemma4RotaryEmbedding` (`rope_variant.py`), `partial_rotary_factor` 0.25 | K only (V is never rotated). The kernel runs over all 512 dims, `inv_freq` is zero-padded: 64 angles, pairs (i, i + 256), so dims [0,64) and [256,320) rotate and the other 384 get cos 1 / sin 0 |
| cache write | `MHATokenToKVPool.set_kv_buffer` | `cache_k.to(float8_e5m2)` and `cache_v.to(float8_e5m2)`: the same torch cast for both (round to nearest, 2 mantissa bits, normal range 2^-14 .. 57344), scales 1.0 |
| assistant | `gemma4_mtp.py` | the MTP assistant ships no `k_proj` / `v_proj` / `k_norm` at all (only q_proj, q_norm, o_proj): its full layer reads the target's layer-59 K and V, so its c is layer 59's |

TP=2 splits the 4 global KV heads 2 + 2; `k_norm.weight` is per head dim and shared by the heads, so both ranks
hold the same c.

### Checkpoint (`hf-mattbucci/gemma-4-31B-AWQ`, `weights.json`)

`k_norm.weight` of every full-attention layer is **uniform over the 512 dims**: one scalar.

| layer | 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 53 | 59 |
|---|---|---|---|---|---|---|---|---|---|---|
| c = k_norm weight (all 512 dims) | 0.061523 | 0.060303 | 0.060547 | 0.064453 | **0.062500** | 0.065430 | 0.064941 | 0.063477 | 0.062988 | 0.060059 |
| c x 16 | 0.9844 | 0.9648 | 0.9688 | 1.0312 | **1.0000** | 1.0469 | 1.0391 | 1.0156 | 1.0078 | 0.9609 |
| dims below 0.05 / below 0.01 / negative | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The same values sit in Google's unquantized QAT base on disk (`gemma-4-31B-it-qat-q4_0-unquantized`,
`weights-qat-unquantized-reference.json`): this is the model, not our AWQ rebuild.

So the "tiny w_d" worry does not apply. A divide by c does not amplify *relative* e5m2 error at all
(e5m2(c n) / c = n (1 + e_K), whatever c is). What c costs is range: K is 16x smaller than V, so K leaves the
e5m2 normal range where |n| < 2^-14 / c, about 1e-3 of a unit-RMS vector (quantified below).

### Live server (one boot of the shipped preset, `capture_hook/`, 63,149-token natural prompt)

The hook wraps `RadixAttention.forward` and `Gemma4Attention.forward`; layers 5, 29, 59, both ranks, all 16
prefill chunks (`capture/hook-lines.jsonl`).

| check | result |
|---|---|
| pool K and V bytes == torch's bf16 -> e5m2 cast of the k / v handed to the attention layer | 100 % on every chunk, both ranks, all three layers |
| unrotated 384 dims, 4096-row chunks: K (bf16) against bf16(c x V) | layer 29 (c = 2^-4): **100.000 % bit-identical**; layers 5 / 59: 74 % identical, max deviation 0.78 % = one bf16 rounding step (K = bf16(n c), not bf16(bf16(n) c)) |
| rotated 128 dims: K against bf16(c x V) | 0.4 % identical, relative RMS deviation 65 or more on every chunk: unrelated, as expected |
| server attributes | k_norm weight uniform, k / v eps 1e-6, `v_norm.with_scale` False, `rope_angles=64, nope_angles=192` |
| V rebuilt from the checkpoint alone (AWQ k_proj dequantized in fp32, the server's real 512-row projection input) against the server's V | cos 0.9989-0.9992, rel-L2 4-5 % (the server ran those rows through its INT8-activation prefill GEMM; the gap was not split further) |

**One thing the claim did not predict:** in the last, 1,709-row chunk the K and V shards were *not* bit-identical
before the norm. On layer 29, where the relation is otherwise exact, 0.03-0.04 % of the bf16 elements differ
on both ranks; layers 5 and 59 show the same signature (max relative deviation of K from c V 0.6-7 instead of
0.0078). Chunks of 2,048 rows or more run the W4A8 prefill path (patch 071), smaller batches the Marlin W4A16
GEMM, and that kernel does not return the same bits for two shards with identical weights. At e5m2 the
difference reaches 4-6 elements per million (`raw-mismatch-layer29.json`: 0 mismatches in 94 M elements of the
30 full chunks, 13 in 2.6 M of the two short ones). Negligible numerically, but it means no scheme can be
bit-exact against the stored V on small batches unless the V shard is copied from the K shard instead of
projected.

## 2. Numerical error

K and V are the bytes the live pool held (above), V_true is the bf16 V the server computed, derived V is
(pool K) / c on the 384 dims. 63,149 rows x 2 KV heads x 384 dims per layer and rank (`vk-error.json`).

### Elementwise, 384 dims

| layer | rank | stored e5m2 V: abs err RMS / V RMS | derived K / c | derived - stored | derived == stored exactly | rel err p50 / p99 stored | rel err p50 / p99 derived | per-dim error RMS, derived / stored (worst dim) |
|---|---|---|---|---|---|---|---|---|
| 5 | 0 | 0.0527 | 0.0527 | 0.0506 | 0.00 % | 0.044 / 0.111 | 0.044 / 0.109 | 1.005 |
| 5 | 1 | 0.0528 | 0.0529 | 0.0507 | 0.00 % | 0.044 / 0.105 | 0.044 / 0.109 | 1.006 |
| 29 | 0 | 0.0526 | 0.0526 | 0.0000 | 99.94 % | 0.044 / 0.105 | 0.044 / 0.111 | 1.000 |
| 29 | 1 | 0.0527 | 0.0527 | 0.0000 | 99.95 % | 0.044 / 0.111 | 0.044 / 0.111 | 1.000 |
| 59 | 0 | 0.0527 | 0.0529 | 0.0744 | 0.00 % | 0.044 / 0.111 | 0.043 / 0.110 | 1.021 |
| 59 | 1 | 0.0527 | 0.0526 | 0.0742 | 0.00 % | 0.044 / 0.111 | 0.043 / 0.110 | 1.010 |

- Derived and stored V are equally far from the bf16 V, on every dim (worst dim +2.1 %).
- They are not the same numbers: with c off a power of two K / c lands off V's e5m2 grid. On layer 59 the two
  errors are uncorrelated (0.00-0.01; difference = sqrt(2) x 5.3 %), on layer 5 half correlated (0.54).
- Underflow: 0.07-0.08 % of the K elements are subnormal or zero, 0.005-0.009 % are zero where the stored V is
  not (against 0.005 % of V itself subnormal). Those elements are below 1e-3 of the vector RMS; they are why layer
  29 reads 99.94 % and not 100 %, and they do not show in any RMS above.
- The rebuild from checkpoint weights gives the same numbers with random hidden states (4,096 Gaussian vectors
  through the real `input_layernorm`: 0.0529 / 0.0529, layer 29 exact on 99.95 %) and with the server's real
  projection input (`reconstruct.json`).

### Attention output o = sum_j p_j V_j

Queries are the server's own rotated q for the last 128 rows of every prefill chunk (2,048 rows x 16 heads per
layer and rank, contexts 3,969 to 63,149 keys, causal), p = softmax(q . K_pool). rel-L2 of o per row and head,
median / p90 / p99:

| layer | rank | keys that matter (1 / sum p^2, median) | stored e5m2 V vs bf16 V | derived V vs bf16 V | derived vs stored | derived error / stored error (median) |
|---|---|---|---|---|---|---|
| 5 | 0 | 286 | 0.0072 / 0.037 / 0.060 | 0.0071 / 0.034 / 0.051 | 0.0051 / 0.016 / 0.054 | 0.99 |
| 5 | 1 | 76 | 0.0133 / 0.039 / 0.050 | 0.0136 / 0.041 / 0.051 | 0.0099 / 0.029 / 0.071 | 1.02 |
| 29 | 0 | 116 | 0.0122 / 0.025 / 0.041 | 0.0122 / 0.025 / 0.041 | 4e-7 / 4e-5 / 5e-5 | 1.00 |
| 29 | 1 | 186 | 0.0182 / 0.047 / 0.092 | 0.0182 / 0.047 / 0.092 | 6e-7 / 4e-5 / 5e-5 | 1.00 |
| 59 | 0 | 56 | 0.0141 / 0.043 / 0.062 | 0.0160 / 0.055 / 0.067 | 0.0202 / 0.087 / 0.117 | 1.07 |
| 59 | 1 | 74 | 0.0145 / 0.066 / 0.082 | 0.0112 / 0.040 / 0.052 | 0.0159 / 0.049 / 0.067 | 0.96 |

The derived V sits inside the noise the cache already has (it is closer to the bf16 output than the stored V
on 33-62 % of the samples, by layer and rank). For scale: the kernels' own arithmetic is at 1.7e-3 against a
float64 reference, the e5m2 rounding of V at 7e-3 to 1.8e-2, and derived-against-stored at 5e-3 to 2e-2. So a
derived-V read changes each global layer's verify output by about as much as the cache dtype does: **exactness
class "approximate, same magnitude as fp8 V"; bit-exact only on layer 29**.

## 3. Is there time to win?

`vfromk_bench.py` reuses the replay harness of `../gemma4-31b-verify-tile-sweep-2026-12-01/` (captured shapes,
dtypes, strides, sequential slot table, CUDA-graph replay, 400 calls x 10 repeats round-robin; 1,600 at 32K)
and adds a copy of `_verify_mla_prefix_stage1` with a `MODE` switch. The pool is synthetic but k_eq_v-consistent
(K = e5m2(bf16(c n)) on the 384 dims, c of layer 59). The copy in stock mode is bit-identical to the tree kernel
and 0.9 % slower (ranges touch). GPU 0 at the 300 W cap. us per call, stage 1 alone, median (min-max):

### Where the stage-1 time goes (shipped tile, 8 heads x 64 keys x 8 warps, 40 splits)

| variant | output | 240,763 keys | vs shipped | 32,731 keys | vs shipped |
|---|---|---|---|---|---|
| (a) shipped tree kernel | valid | 1207 (1200-1224) | | 178 (175-179) | |
| copy of stock (control) | valid, bit-identical | 1218 (1211-1229) | +0.9 % | 179 (177-180) | +0.3 % |
| no P.V at all: QK dot + softmax + K load | wrong | 634 (618-640) | -47.5 % | 95 (94-96) | -46.5 % |
| stock, every V read confined to 64 hot rows (V traffic gone, all instructions kept) | wrong | 1142 (1132-1153) | **-5.4 %** | 169 (167-170) | -5.2 % |
| **(b) no V read: P.V operand = the K rows, read a second time from cache** | wrong | 1129 (1116-1139) | **-6.4 %** | 166 (166-169) | -6.5 % |
| (b) as written in the brief: P.V operand = trans(K tile) | | does not compile: shared memory 131,072 B needed, 101,376 B limit | | same | |
| only the 128 rotated dims: [N,128] V gather + 128-wide dot | wrong | 854 (848-863) | -29.2 % | 126 (126-128) | -29.0 % |

Reading: 634 us (53 %) is the QK side, 573 us (47 %) the P.V side; of those 573, V's memory traffic is 65 us and
the whole V load 78 us. The read moves 493 MB in 1.2 ms, 408 GB/s: the kernel is bound by its two 64-row x
512-wide tensor-core dots, not by bytes, which is the patch 083 finding again. Skipping 384 of 1,024 bytes per
key-head therefore buys at most 6.4 %. **(b) < 10 %: dead for lack of headroom, whatever the exactness.**

The 128-dim side alone (gather + 128-wide dot) costs 220 us, 38 % of the full 512-wide P.V: a quarter of the
columns is not a quarter of the cost.

### (c) prototypes: all of K, 128 dims of V, one multiply by 1/c

All valid ones match a float64 reference built with the derived V to 1.7e-3 at 240,763 keys and 2.0e-3 at
32,731 (the stock kernel's own distance to its reference) and replay bit-identically from their CUDA graph. On
this Gaussian pool the derived-V output is 1.7e-2 / 3.9e-2 away from the stored-V output.

| tile | variant | 240,763 keys | vs shipped | 32,731 keys |
|---|---|---|---|---|
| 8x64x8 | where(rot, masked V load, trans(K)) | does not compile (139,264 B) | | |
| 8x64x8 | [N,128] V gather + 128-wide dot, P.K^T on 512 dims | does not compile (131,072 B) | | |
| 8x64x8 | transposed accumulate acc^T += K . P^T (K as left operand), with or without the 128-dim side | does not compile (131,072 B) | | |
| 8x64x8 | masked V load + full cached K re-read, where() | does not compile (139,264 B) | | |
| 8x64x8 | one load, pointer select per column (128 from V, 384 from the K rows) | 2483 (2467-2493) | **+105.8 %** | 351 (+97 %) |
| 8x32x8 | tree kernel on this tile | 1601 (1590-1616) | +32.7 % | 230 |
| 8x32x8 | upper bound here: trans(K), no V | 1416 (1413-1432) | +17.4 % | 201 |
| 8x32x8 | **[N,128] V gather + 128-wide dot, P.K^T (best valid prototype)** | 1778 (1775-1794) | **+47.3 %** | 259 (+46 %) |
| 4x32x4 | tree kernel on this tile | 1446 (1439-1464) | +19.8 % | 206 |
| 4x32x4 | where(rot, masked V load, trans(K)) | 2224 (2217-2236) | +84.3 % | 317 |
| 4x32x4 | [N,128] V gather + 128-wide dot, P.K^T | 2389 (2379-2403) | +98.0 % | 342 |
| 4x32x4 | masked V load + cached K re-read, where() | 2079 (2073-2095) | +72.3 % | 299 |

Why they lose: (1) `tl.dot` needs K in shared memory once per operand layout, and K (64 keys x 512 x bf16 =
64 KB) as operand of both dots is 128 KB; the stock kernel fits because K's and V's copies do not coexist.
(2) At 32 keys it fits, but that tile is 33 % slower before anything is saved, and even its trans(K) bound stays
17 % above shipped. (3) Feeding P.V from a second cached read keeps the tile but a per-column source select
breaks the vectorized 512-byte row loads (2x), and two loads merged by `where()` need a third operand buffer.
(4) The split form pays 220 us for the 128-dim side to save 78. The transposed forms on the 4-head tiles are
pathological (17-117 ms a call, `kernel-timing-transposed-smoke.json`). Full table: `tables.md`.

### Per MTP cycle

| | per verify read, 240,763 keys | per cycle (10 reads) at 240,763 | scaled to 258,029 keys (cycle 33.9 ms) |
|---|---|---|---|
| shipped | 1207 us | 12.1 ms | 12.9 ms |
| ceiling (b) | -78 us | -0.78 ms | **-0.84 ms -> 33.1 ms (-2.5 %)** |
| best valid prototype (8x32x8 split) | +571 us | +5.7 ms | +6.1 ms -> about 40 ms |
| at 32,731 keys: ceiling (b) | -12 us | -0.12 ms of 22.8 ms | |

Scaling by key count is arithmetic, not a measurement. The draft's 5 reads are top-pages now (16,443 keys,
about 85 us each): the same idea is worth at most 0.09 ms a cycle there.

### The draft / plain-decode kernel has more room, outside the default cycle

`_fwd_grouped_kernel_stage1` already has a `v = trans(k)` path (`HAS_MLA`), which is (b) for that kernel:

| splits | 240,763 keys: stock -> no V load | saving | 32,731 keys |
|---|---|---|---|
| 64 (shipped) | 743 -> 624 us | -120 us (-16.1 %) | 115 -> 91 (-20.5 %) |
| 40 | 660 -> 536 us | -124 us (-18.7 %) | 100 -> 79 (-21.8 %) |

One row per head and an fp32 P.V dot: this kernel is closer to memory-bound and trans(K) costs it no shared
memory. It only matters with `SPEC_DECODE=0` (10 such reads a token, a ceiling of about 1.2 ms of a ~22 ms step
at 240K) or with the top-pages read off. A correct 128 + 384 hybrid of it was not prototyped.

## 4. What a served implementation would have needed (for the record)

- **Kernel variants:** a global-layer variant of `_verify_mla_prefix_stage1` (the 50 sliding layers have their
  own `v_proj` and keep the stock kernel) and of `_fwd_grouped_kernel_stage1`; the split-KV short-turn route
  (patch 070), the Triton extend kernel and flashinfer's paged prefill (patch 080) could stay on the stored V as
  long as V stays stored.
- **c at launch:** `layer.self_attn.k_norm.weight`, checked uniform, as a per-layer 1/c vector (1.0 on the 128
  rotated dims); the assistant's full layer takes target layer 59's. The verify kernel already has a `v_scale`
  argument, but it scales all 512 dims.
- **Graph capture:** nothing special: one more constant pointer per layer launch.
- **TP=2:** nothing: c is per dim, the heads are sharded, no rank needs the other's data.
- **Stage 2** (the draft rows' own bf16 K / V) is untouched.
- **Quality gate it would have required:** kernel against a float64 derived-V reference at the stock kernel's
  1.7e-3; then, since text identity cannot gate anything at depth on this preset, the task gates on the on arm:
  caps 5/5, needle with the natural haystack at 131K and 240K (the stock filler was blind to the 26B e5m2
  loss), the 256K reasoning probe, MMLU + HumanEval, and accepted tokens per cycle on the 8-question sample at
  131K and 250K; cycle ms on two interleaved boots per arm.

## Side observations (not measured further)

- **The redundancy is worth memory, not time.** The pool holds [284,573, 2, 512] e5m2 for K and for V per global
  layer and rank: 5.8 GB a card over 10 layers, of which the 384 redundant V dims are 2.2 GB a card. Dropping
  them needs every reader of a global layer's V converted, flashinfer's prefill included, and the read kernels
  above get slower, not faster.
- **Folding c into q** (k_norm weight 1, q_norm weight x c at load; same logits in exact arithmetic) would make
  K and V the same bf16 numbers on the 384 dims, so no divide and no underflow gap. It moves the rounding
  change from V to K, still needs the task gates, and does not help the timing.
- **The V shard of `qkv_proj` is computed although it equals the K shard** (10 % of that GEMM's output on 10 of
  60 layers), and on the Marlin path the two copies differ in 0.03-0.04 % of the elements (layer 29).

## Not verified

- **Decode / verify rows (1 to 6 per batch).** They run inside CUDA graphs; the hook captures eager extend
  batches of 64 rows or more. That their K / V follow the same relation rests on the code path being the same
  and on the 1,709-row chunk (same Marlin W4A16 GEMM); the cause of that kernel's shard mismatch was not looked
  into.
- **Depth and coverage of the error study:** one natural prompt, 63,149 tokens, layers 5 / 29 / 59 of 10 (the
  weights of all 10 were read). The attention-output numbers use prefill-time queries, not verify rows, and
  nothing was measured at 240K keys.
- **No served run.** No cycle ms, tok/s, acceptance or task quality was measured for any variant: per-cycle
  numbers are kernel us x 10, on one GPU, one kernel in a loop, synthetic Gaussian tensors (the predecessor
  harness reproduced the served profile to +2 % for this kernel). No kernel was written against the tree.
- **The bound is for Triton as it lowers `tl.dot` on sm_86.** A hand-written CUDA kernel that feeds both
  tensor-core dots from one copy of K is not ruled out by the compile failures; the hot-rows row says what it
  could reach at most on the traffic side (5.4 %), and the cached-K row 6.4 %.
- **A correct hybrid of the draft / plain-decode kernel** was not written; its 16-19 % is an upper bound.
- **Other Gemma 4 checkpoints** (26B, 12B, 21b-reap) and the reference transformers implementation were not
  compared; only this tree and this checkpoint (plus the k_norm values of the QAT base).
- The memory figure under "Side observations" is arithmetic from the captured buffer shapes.

## Files

- `README.md`, `tables.md` (every row of every table, from `make_tables.py`).
- Part 1: `inspect_weights.py` -> `weights.json`; `weights-qat-unquantized-reference.json`.
- Part 2: `capture_hook/sitecustomize.py` (read-only hook, inert without `GEMMA_VK_CAPTURE_DIR`),
  `capture_chain.sh`, `capture_request.py`, `capture/` (chain log, request usage, the hook's per-chunk
  stats); `vk_error_analysis.py` -> `vk-error.json`; `raw_mismatch_layer29.py` -> `raw-mismatch-layer29.json`;
  `reconstruct_from_checkpoint.py` -> `reconstruct.json`. The raw capture (1.7 GB of K / V tensors on tmpfs)
  and the server log were deleted, not copied.
- Part 3: `vfromk_bench.py` (prototype kernel + bench) -> `kernel-timing.json` (8.5 min);
  `kernel-timing-transposed-smoke.json` (100 calls x 3, the transposed modes on every tile).
- Rerun: `source scripts/common.sh && activate_conda && setup_nvidia_env; unset CUDA_VISIBLE_DEVICES; export
  PYTHONNOUSERSITE=1 TRITON_CACHE_DIR=<tmpfs dir>`, then `python inspect_weights.py`,
  `python vfromk_bench.py --out kernel-timing.json`, `bash capture_chain.sh <tmpfs dir> 203000`,
  `python vk_error_analysis.py <tmpfs dir> vk-error.json`, `python reconstruct_from_checkpoint.py
  reconstruct.json <tmpfs dir>`.
