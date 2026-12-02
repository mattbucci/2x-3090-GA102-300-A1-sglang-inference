# gemma4-31b: a cheaper softmax.V dot in the target-verify kernel? Phase 1 microbench (2026-12-02)

Kernel microbench on one RTX 3090 (GPU 0, 300 W cap, nothing else running) at the server's captured verify
shape. Phase 1 only: the decision rule stopped the work there. **The serving tree
(`/data/sglang-rebase-v0523`) was imported, never edited** (`verify_mla.py` still carries its 2026-11-14
mtime), so there are no backups and no diff. `scripts/launch.sh` is untouched, no server was started,
nothing is committed.

## Verdict: null

**The shipped kernel already runs the variant the brief asks for.** The premise ("the P.V `tl.dot` runs in
fp32") holds for the extend kernel (patch 011 / 075) and the grouped decode kernel (patch 083), not for
`_verify_mla_prefix_stage1`:

- The tree line is `acc += tl.dot(p.to(v.dtype), v)` with `v = tl.load(...).to(CDT)`, and under `UPCAST_K`
  (the captured launch: Q bf16, K/V float8_e5m2, `UPCAST_K=True`) `CDT` is bf16. P is cast to bf16, V is
  upcast to bf16, the result accumulates into the fp32 `acc`. That is variant (b), word for word.
- The compiled kernel says the same: 256 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` per warp at the
  shipped tile, 128 for QK and 128 for P.V (the no-P.V build has 128). No fp32 or tf32 dot anywhere.
- Variant (b) written out explicitly compiles to the same opcode histogram (4,121 instructions), returns
  **bit-identical** stage-1 partials and final outputs on all five input regimes at both depths, and times
  1205 us against 1205 us.

What is left to gain from the dot's dtype is small:

| at 240,763 keys, shipped tile | stage 1, us | vs shipped | valid output |
|---|---|---|---|
| (a) shipped | 1205 | | |
| (b) P and V in bf16, fp32 acc | 1205 | -0.0 % | bit-identical to shipped |
| (c) P bf16, V left in e5m2 | does not compile | | |
| (d) P and V in fp16, fp32 acc | 1164 | **-3.5 %** | yes, 2e-4 to 3e-3 from shipped |
| (e) best in-brief: fp16 with `acc` passed into the dot | 1161 | **-3.7 %** | yes, same numbers as (d) |
| beyond the brief: fp16 for the QK dot as well | 1116 | **-7.4 %** | yes, 2e-4 to 3e-3 from shipped |

**Best variant inside the brief: -3.7 %. Best of anything measured: -7.4 %. Both are under the 10 % bar, so
phases 2 and 3 were not run.** Per MTP cycle at 258K (33.9 ms, 10 such reads): -0.45 ms (-1.3 %) for (d),
-0.96 ms (-2.8 %) for fp16 on both dots; arithmetic from the kernel times, not a served measurement.

## Timing

`pv_bench.py` reuses the tile sweep's replay harness (captured shapes, dtypes, strides, sequential int64 slot
table, CUDA-graph replay) and times `pv_kernel._pv_stage1`, a line-for-line copy of the tree kernel with a `PV`
switch on the dot. 400 calls x 10 repeats round-robin (1,600 calls at 32K); us per call, median (min-max).
6 rows padded to 8, 8 heads x 64 keys x 8 warps, 1 stage, 40 splits, K/V e5m2, `UPCAST_K`.

| variant | 240,763 keys | vs shipped | 32,731 keys | vs shipped |
|---|---|---|---|---|
| (a) shipped tree kernel | 1205 (1159-1210) | | 177.6 (175-179) | |
| copy of the tree kernel (control) | 1206 (1167-1212) | +0.1 % | 177.3 (176-180) | -0.2 % |
| (b) `p.to(bf16)` x `v.to(bf16)`, fp32 acc | 1205 (1176-1211) | -0.0 % | 177.0 (175-178) | -0.3 % |
| (c) `p.to(bf16)` x V left in float8_e5m2 | does not compile: `Unsupported rhs dtype fp8e5` | | same | |
| P rounded to e5m2 x V e5m2 (upstream's non-upcast line) | 1159 (1147-1167) | -3.9 % | 171.2 (171-173) | -3.6 % |
| (d) `p.to(fp16)` x `v.to(fp16)`, fp32 acc | 1164 (1156-1171) | -3.5 % | 171.4 (171-173) | -3.5 % |
| (e) bf16 operands, `acc` passed into `tl.dot` | 1201 (1195-1212) | -0.3 % | 177.8 (177-179) | +0.1 % |
| (e) fp16 operands, `acc` passed into `tl.dot` | 1161 (1149-1171) | -3.7 % | 171.3 (171-173) | -3.6 % |
| (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1886 (1877-1891) | +56.5 % | 283.2 (283-284) | +59.5 % |
| (e) bf16 operands, `out_dtype=float16` | 1206 (1195-1215) | +0.0 % | 177.9 (176-179) | +0.1 % |
| (e) fp16 operands, P pre-scaled by 2^12 | 3277 (3274-3278) | +171.9 % | 476.5 (476-477) | +168.2 % |
| beyond the brief: fp16 for both dots (q, K, P, V) | 1116 (1107-1129) | -7.4 % | 165.8 (164-167) | -6.7 % |
| fp32 P x fp32 V, tf32 dot | 2373 (2353-2378) | +96.9 % | 340.8 (340-342) | +91.9 % |
| fp32 P x fp32 V, ieee dot | does not compile: shared memory 212,992 B, limit 101,376 B | | same | |
| no P.V at all (floor, wrong output) | 632 (620-637) | -47.6 % | 95.6 (95-96) | -46.2 % |

Notes on the rows:

- **(c)** Triton 3.8 rejects a dot whose operands differ in dtype. With both operands in e5m2 it compiles, but
  not to an fp8 dot: Ampere has none, Triton widens both to fp16 (`f32.f16.f16.f32` in the PTX). So that row
  is the fp16 dot with P rounded to 2 mantissa bits: same speed as (d), ten times the error.
- **(d) is faster for the conversion, not for the dot.** The instruction count and the tensor-core work are the
  same; e5m2 and fp16 share a 5-bit exponent, so e5m2 -> fp16 is a byte shift, while e5m2 -> bf16 re-biases the
  exponent (`ptx-opcodes.json`: 128 fewer `mul.f32`, 128 fewer `lop3`, 64 fewer `shl` and 64 fewer `shr` in the
  kernel's PTX, 4,121 -> 3,577 instructions).
  Doing the same to K is what the last valid row adds.
- **`acc` inside the dot** is what Triton already emits for `acc += dot` (same opcode histogram, bit-identical).
  **`out_dtype=float16` with bf16 operands is ignored** (same code, bit-identical). With fp16 operands it is a
  real `f16.f16.f16.f16` dot and costs 57 %.
- **An fp32-operand dot would be twice as slow**, which is why the kernel was never there: the tf32 form needs
  256 `m16n8k8` instructions for the 128 it replaces, and true fp32 does not fit shared memory. On the 32-key
  tile the tf32 form is +37 % over that tile's own stock kernel (`tables.md`).
- The floor row reproduces the V-from-K study (634 us there, 632 here): the P.V half is 573 us, and a dtype
  change moves 42 of them.

## Output error

There is no shipped fp32 result to compare against, so every variant is compared with the shipped (bf16)
output and with a float64 reference built from the same stored bytes. The same reference with the bf16 V the
cache was rounded from gives what e5m2 storage of V costs on these inputs. rel-L2 (max abs); stage 1 = the 40
partial outputs [16 heads, 40 splits, 6 rows, 512], final = [6 rows, 16 heads, 512] after stage 2.
Variant columns are distances from the shipped output.

**240,763 keys**

| inputs (keys that matter, median) | | e5m2 storage of V | shipped vs float64 | (b) | fp32 operands, tf32 | P rounded to e5m2 | (d) fp16 | fp16 dot, fp16 output per tile | fp16 for both dots |
|---|---|---|---|---|---|---|---|---|---|
| random (2,148) | stage 1 | 5.3e-02 (1.5e-01) | 1.9e-03 (5.1e-03) | 0 | 1.7e-03 (7.8e-03) | 2.7e-02 (3.0e-02) | 1.7e-03 (7.8e-03) | 1.9e-03 (7.8e-03) | 1.7e-03 (7.8e-03) |
| | final | 5.3e-02 (1.2e-02) | 2.5e-03 (6.3e-04) | 0 | 2.4e-03 (9.8e-04) | 2.3e-02 (2.4e-03) | 2.4e-03 (9.8e-04) | 2.6e-03 (9.8e-04) | 2.4e-03 (9.8e-04) |
| flat (240,638) | stage 1 | 5.2e-02 (2.9e-03) | 2.0e-03 (1.7e-04) | 0 | 2.2e-03 (2.4e-04) | 4.7e-02 (3.4e-03) | 2.1e-03 (2.4e-04) | 2.2e-03 (2.4e-04) | 2.1e-03 (2.4e-04) |
| | final | 5.6e-02 (3.6e-04) | 2.7e-03 (2.8e-05) | 0 | 3.1e-03 (3.1e-05) | 4.9e-02 (4.3e-04) | 3.0e-03 (3.1e-05) | 3.1e-03 (3.1e-05) | 3.0e-03 (3.1e-05) |
| sharp (2) | stage 1 | 5.3e-02 (4.4e-01) | 1.5e-03 (1.2e-02) | 0 | 7.2e-04 (1.6e-02) | 9.1e-03 (1.3e-01) | 7.2e-04 (1.6e-02) | 7.6e-04 (1.6e-02) | 7.2e-04 (1.6e-02) |
| | final | 5.3e-02 (2.5e-01) | 1.8e-03 (1.3e-02) | 0 | 2.3e-04 (7.8e-03) | 1.4e-03 (2.3e-02) | 2.2e-04 (7.8e-03) | 2.3e-04 (7.8e-03) | 2.2e-04 (7.8e-03) |
| one key at logit +12 (486) | stage 1 | 5.3e-02 (1.8e-01) | 1.8e-03 (7.8e-03) | 0 | 1.4e-03 (7.8e-03) | 2.1e-02 (5.7e-02) | 1.4e-03 (7.8e-03) | 1.6e-03 (1.6e-02) | 1.4e-03 (7.8e-03) |
| | final | 5.3e-02 (1.3e-02) | 2.4e-03 (8.8e-04) | 0 | 1.8e-03 (9.8e-04) | 1.3e-02 (2.9e-03) | 1.8e-03 (9.8e-04) | 2.1e-03 (9.8e-04) | 1.8e-03 (9.8e-04) |
| one key at logit +30 (1) | stage 1 | 5.3e-02 (2.5e-01) | 1.2e-03 (3.9e-03) | 0 | 1.1e-03 (7.8e-03) | 1.7e-02 (5.7e-02) | 1.1e-03 (3.9e-03) | 1.2e-03 (7.8e-03) | 1.1e-03 (3.9e-03) |
| | final | 5.3e-02 (2.5e-01) | 4.4e-07 (3.8e-06) | 0 | 0 | 0 | 0 | 0 | 0 |

0 = bit-identical. The 32,731-key table has the same picture (`tables.md`; fp16 final 2e-4 to 3.0e-3).

Reading:

- **The fp16 dot is inside existing noise.** It moves the final output by 2e-4 to 3e-3. E5m2 storage of V
  moves it by 5.3e-2 on the same inputs (18 times the worst fp16 cell), and by 0.7e-2 to 1.8e-2 (median, real
  queries and real cache bytes) in the V-from-K receipts. The second pair is synthetic against real, so it
  is a scale, not a ratio.
- **Most of that 2e-3 is not the dot.** The shipped kernel itself sits 1.7e-3 to 2.7e-3 from float64, and so
  does every valid variant: both stages store bf16 (8 significant bits; an estimate of about 1.6e-3 a store,
  not separated by measurement). Against float64,
  fp16 is equal to shipped on random / sharp / planted inputs and slightly closer on flat ones (2.4e-3 vs
  2.7e-3: fp16 keeps 11 bits of each weight, bf16 keeps 8).
- **Small weights are not lost.** With one key holding all the mass the final output is bit-identical in every
  variant. fp16 flushes weights under 3e-8 of a split's running maximum, but a split holds 6,019 keys, so the
  mass that can vanish is bounded by 1.8e-4 of the split (arithmetic, not a measured worst case).
- **Rounding P to e5m2 is the one variant outside the kernel's own noise**: 1.3e-2 to 4.9e-2, the same size
  as the cache's V error. `UPCAST_K` (patches 070 / 081) is what keeps the shipped kernel off that line.
- fp16 on the QK side changes the logits slightly (lse not bit-identical on 5 of 10 cells): bf16 -> fp16 is
  not exact for |q| under 6e-5. The output distance is unchanged.

## Why this is a null and what is left

- Phase 1's question has the answer "already shipped": the bf16 dot the brief proposes is the kernel's dot.
- The only dtype lever left is fp16, and it buys conversion cost, not dot cost: -3.5 % with P.V alone,
  -7.4 % with both dots. A served switch would be about 1 ms of a 33.9 ms cycle at best, on a change to what
  the target computes, with the full quality gate attached. Under the bar; not built.
- If it is ever revisited: fp16 on the QK side needs a range check first (bf16 q above 65,504 becomes inf in
  fp16; q is RMS-normalized, so it should not happen, but it was not measured on real queries), and the tile
  sweep would have to be repeated for the fp16 kernel (shared memory is unchanged at 98,304 B, so 128 keys
  still do not fit).
- The kernels that do run an fp32 P.V dot are the draft / plain-decode kernel and the extend kernel. The
  draft's reads are top-pages now (about 85 us each), so that is not a default-cycle lever either.

## Not verified

- **Nothing was served.** No cycle ms, tok/s, acceptance, needle, reasoning probe, MMLU / HumanEval or
  capability run exists for any variant: phases 2 and 3 were skipped by the decision rule. The per-cycle
  figures are kernel us x 10 reads, scaled by key count.
- **Synthetic tensors.** Gaussian K / V pools and queries at the captured shapes, one GPU, one kernel in a
  loop. Timing does not depend on the values; the error tables do. Real attention was not replayed here; the
  real-data fp8 figure is quoted from the V-from-K receipts (63K tokens, layers 5 / 29 / 59).
- **The fp16 variants on real q / K ranges** (overflow above 65,504, precision under 6e-5).
- **The sliding-window verify shape** (50 of the 60 verify visits, 12 us each) was not timed with any variant;
  its launch signature was checked only.
- **Rank 1 / GPU 1** was not benched (both ranks captured the same signature).
- **(b)'s instruction stream is not byte-identical PTX** to the tree kernel's: same opcode histogram and
  bit-identical outputs, but the normalized text hashes differ (register numbering was not diffed further).
  The verbatim copy (PV 0) does hash identically.
- A hand-written CUDA kernel, or an fp8-native dot on newer hardware, is outside what Triton lowers here.

## Files

- `README.md`, `tables.md` (every row: signatures, PTX census, timing on both tiles, errors; from
  `make_tables.py`).
- `pv_kernel.py`: the kernel copy with the `PV` switch (list of variants in its docstring).
- `pv_bench.py` -> `kernel-timing.json` (6.5 min), `kernel-bench.log`.
- `ptx_compare.py` -> `ptx-opcodes.json` (opcode histograms, tree kernel vs variants).
- Launch signatures: the tree path and the copy kernel are identical to
  `../gemma4-31b-verify-tile-sweep-2026-12-01/server-capture-rank0.jsonl` (`sigcheck`, `sigcheck_copy` in the
  JSON).
- Backups / diff: none, the tree was not changed.
- Rerun: `source scripts/common.sh && activate_conda && setup_nvidia_env; unset CUDA_VISIBLE_DEVICES; export
  PYTHONNOUSERSITE=1 TRITON_CACHE_DIR=<tmpfs dir>`, then `python pv_bench.py --out kernel-timing.json`,
  `python ptx_compare.py ptx-opcodes.json`, `python make_tables.py > tables.md`.
