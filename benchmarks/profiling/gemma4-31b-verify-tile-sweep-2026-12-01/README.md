# gemma4-31b: tile sweep of the two depth-bound attention kernels of an MTP cycle (2026-12-01)

Kernel microbench on one RTX 3090 (300 W cap, nothing else running), with tensors of exactly the dtypes, shapes and
strides the server passes, at the two depths the natural-prompt bench serves as "250K" (240,763 keys) and "32K"
(32,731 keys). Not committed, nothing applied to `scripts/launch.sh` or the serving tree.

## Verdict

- **Target verify kernel (`_verify_mla_prefix_stage1`): null.** The shipped configuration (8 heads x 64 keys x 8 warps,
  1 pipeline stage, 40 splits) is within 1.1 % of the best configuration measured at 240,763 keys (41 splits: 1210 vs
  1224 us, ranges touching; the earlier passes of the same pair read -1.9 % and -4.2 %) and is the best at 32,731 keys.
  No other tile is within 15 % at depth (10 % at 32K) at any split count. 41 is also the last value before a cliff:
  42 splits is +59 %.
- **Draft decode over the target KV (`_fwd_grouped_kernel_stage1`): one candidate, small.** The split count, not the
  tile: 64 splits x 2 head tiles = 128 programs on 82 SMs, and with the patch 083 tile the kernel behaves as one
  program per SM (82 programs is the edge, 84 are +28 %), so the last 46 run as a ragged second wave. **40 splits (80 programs): 759 -> 675 us a call at 240,763 keys (-11.1 %),
  133 -> 110 us at 32,731 (-17.4 %)**, output within 2.4e-4 of the shipped output and at the same distance from the
  float64 reference. 41 splits reads 659 us (-13.1 %) deep and 112 us shallow; 42 is +28 % deep.
- **Per cycle** the multipliers are 10 and 5, not 60 and 20 (see "Where the visits are"): the candidate is worth
  5 x 84 us + 15 x 0.7 us = **0.43 ms of the 36.7 ms cycle at depth (1.2 %)**, 0.12 ms at 32K. With a code change
  (decode `num_stages` 2 -> 3, tile 32 x 4, 41 splits) the decode side reaches 0.78 ms; adding verify at 41 splits
  (0.14 ms) the whole sweep tops out near 0.9 ms, 5.6 % of the 16.3 ms depth cost. Tile configuration is not where
  that cost goes away.

To try the candidate (not applied here): `GEMMA_KV_SPLITS=40 scripts/launch.sh gemma4-31b` -- an existing knob of the
preset, it becomes `--triton-attention-num-kv-splits 40`. A/B it on cycle ms against the default 64, two interleaved
boots per arm. It also changes the plain (`SPEC_DECODE=0`) decode step, which runs the same kernel on the same shape
10 times a step (inferred from the shape, not measured here).

## Where the visits are

The profile's "60 verify visits at ~208 us" and "20 draft visits at ~210 us" are averages over two shapes. The target
has 10 full-attention layers (5, 11, ..., 59) and 50 sliding-window layers (window 1024); the assistant has 3 sliding
layers and 1 full layer, run 5 times a cycle. Stage 1 alone, this bench:

| per cycle | shape | us a visit, 240,763 keys | implied by the profile |
|---|---|---|---|
| 10 verify visits | 6 rows x 16 heads over 2 KV heads x 512, full prefix | 1211 | (12,464 - 50 x 12.0) / 10 = 1187 |
| 50 verify visits | 6 rows x 16 heads over 8 KV heads x 256, 1,023 keys | 12.0 | |
| 5 draft visits | 1 row x 16 heads over 2 KV heads x 512, full prefix | 746 | (4,198 - 15 x 15.6) / 5 = 793 |
| 15 draft visits | 1 row x 16 heads over 8 KV heads x 256, 1,023 keys | 15.6 | |

The bench reproduces the profile to +2 % (verify) and -6 % (draft decode). One global visit reads 493 MB (240,763 keys
x 2 heads x 512 bytes x K and V): 407 GB/s in the verify kernel, 661 GB/s in the decode kernel.

## Captured call shapes

From a live `scripts/launch.sh gemma4-31b --port 23334` boot and one 250,000-token natural-prompt request
(`actual_input_tokens` 240,758, `capture-request-250k.json`), through `capture_hook/sitecustomize.py` on `PYTHONPATH`
(wraps triton's `JITFunction.run`; no file under `/data/sglang-rebase-v0523` was touched). Both ranks captured the same
signatures (`server-capture-rank{0,1}.jsonl`); the launches below are the ones baked into the CUDA graphs.

**(a) target verify, global layer** -- `_verify_mla_prefix_stage1`, grid (1, 2, 40)

| argument | value |
|---|---|
| Q | bf16 [6, 16, 512], strides [10240, 512, 1], not contiguous (a view of the fused q/k/v row, 20 heads wide) |
| K_Buffer, V_Buffer | float8_e5m2 [284573, 2, 512], strides [1024, 512, 1] |
| kv_indices / kv_indptr / qo_indptr | **int64** [1572864] / int32 [2] / int64 [2] |
| Att_Out / Att_Lse | bf16 [1, 16, 40, 8, 512] / fp32 [1, 16, 40, 8] |
| sm_scale, k_scale, v_scale | 1, 1.0, 1.0 |
| constexprs | H_Q 16, KV_GROUP_NUM 8 (2 KV heads a rank), L_EXT 8 (6 rows padded), BLOCK_H 8, BLOCK_N 64, NOPE_DIM = V_HEAD_DIM 512, PE_DIM 0, UPCAST_K True, SLIDING_WINDOW_SIZE 0 |
| launch | num_warps 8, num_stages 1; stage 2 `_verify_mla_combine_stage2` grid (1, 16), 4 warps |

A tile is 64 rows (8 heads x 8 padded rows, 48 real) x 64 keys; 2 head blocks x 40 splits = 80 programs.
Sliding-window layers take the same kernel with BLOCK_H 2 (KV_GROUP_NUM 2), grid (1, 8, 40), K/V [14229, 8, 256],
SLIDING_WINDOW_SIZE 1023.

**(b) draft decode over the target KV, global layer** -- `_fwd_grouped_kernel_stage1`, grid (1, 2, 64)

| argument | value |
|---|---|
| Q | bf16 [1, 16, 512], contiguous |
| K_Buffer, V_Buffer | float8_e5m2 [284573, 2, 512], strides [1024, 512, 1] -- a target global layer's buffers (the assistant's full layer binds to the target's last full-attention layer's KV) |
| kv_indices / kv_indptr / num_kv_splits | **int64** [262144] / int32 [2] / int32 [1] = 64 |
| Att_Out / Att_Lse | fp32 [1, 16, 64, 512] / fp32 [1, 16, 64] |
| sm_scale_withk | 1.0 |
| constexprs | kv_group_num 8, q_head_num 16, BLOCK_H 16 (8 valid rows a tile), BLOCK_N 64, BLOCK_DMODEL = BLOCK_DV 512, MIN_BLOCK_KV 32, IS_GFX1250 True (bf16 QK dot, fp32 P.V dot), PAGE_SIZE 1, USE_PDL False |
| launch | num_warps 8, num_stages 2; stage 2 `_fwd_kernel_stage2` grid (1, 16), MAX_KV_SPLITS 64 |

Slot table at depth, read from the draft's graph buffers during decode: 240,763 keys, slots 1..240763 in order
(step +1 on 100 % of entries), 64 splits. The assistant's three sliding layers take the same kernel at grid (1, 8, 64)
over [14229, 8, 256] with the same split tensor.

`tile_sweep.py` replays the shipped configuration through the server's entry points (`verify_shared_kv_fwd`,
`decode_attention_fwd`) and through its own direct launch: all 12 launch signatures (both kernels, both stages, global
and sliding shape) are identical to the captured ones, field for field (`sigcheck` in the JSON).

## Method

Each configuration's full call (stage 1 + stage 2) is captured into a torch CUDA graph, as the server runs it, and
replayed 200 times (800 at 32K) between `torch.cuda.synchronize()`, 5 repeats round-robin across the configurations of
a set; the second pass (`--fine`) uses 400 calls x 10 repeats and times stage 1 alone as well. Median, min-max in the
tables. Configurations more than 1.5x off the pace get a quarter of the calls. Every timed row (772) passed three
checks: the graph replay reproduces the eager output bit for bit, the output is finite, and its rel-L2 distance to a
float64 torch reference stays at the shipped configuration's level (2.3e-3 verify, 1.7e-3 decode -- that distance is
the e5m2 / bf16 arithmetic, not the tile). GPU 0 at the 300 W cap throughout (57-60 C).

## Verify kernel

Tile sweep at the shipped split bound, 77 tiles (block_h 2 / 4 / 8, block_n 16-256, warps 2-16, stages 1-3), 56 fit
shared memory; fastest 12 (all in `results.json`):

| block_h | block_n | warps | stages | 240,763 keys: us (vs shipped) | min–max | 32,731 keys: us (vs shipped) | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|---|
| 8 | 64 | 8 | 1 | 1236 (+0.0 %) **(shipped)** | 1232–1240 | 208 (+0.0 %) | ok 0.0e+00 / 2.3e-03 |
| 4 | 32 | 4 | 1 | 1502 (+21.5 %) | 1439–1510 | 230 (+10.1 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 128 | 16 | 1 | 1503 (+21.6 %) | 1487–1516 | 250 (+19.9 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 128 | 8 | 1 | 1518 (+22.8 %) | 1506–1557 | 258 (+23.9 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 64 | 8 | 1 | 1556 (+25.8 %) | 1544–1586 | 244 (+17.2 %) | ok 0.0e+00 / 2.3e-03 |
| 8 | 32 | 8 | 1 | 1640 (+32.6 %) | 1635–1648 | 249 (+19.4 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 32 | 4 | 3 | 1717 (+38.9 %) | 1708–1799 | 272 (+30.7 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 32 | 8 | 3 | 1847 (+49.4 %) | 1824–1865 | 284 (+36.4 %) | ok 2.0e-03 / 2.3e-03 |
| 4 | 16 | 4 | 2 | 1962 (+58.7 %) | 1880–1964 | 294 (+41.1 %) | ok 9.8e-04 / 2.3e-03 |
| 4 | 16 | 4 | 1 | 1964 (+58.9 %) | 1950–1966 | 288 (+38.3 %) | ok 9.8e-04 / 2.3e-03 |
| 4 | 64 | 16 | 1 | 1976 (+59.9 %) | 1926–1982 | 301 (+44.5 %) | ok 0.0e+00 / 2.3e-03 |
| 4 | 32 | 8 | 2 | 2025 (+63.8 %) | 2001–2052 | 309 (+48.3 %) | ok 2.0e-03 / 2.3e-03 |

A 64-row tile fits at 16 keys with any pipeline depth, at 32 / 64 keys only at `num_stages` 1 and not from 128 keys;
the 32-row tile fits to 128 keys at one stage. 4 / 16 warps on the shipped tile are 6.3x / 2.9x slower. The best other
tile over 14 split bounds is block_h 4 x 128 keys x 16 warps at 20 splits: 1443 us (+15 %).

Split bound on the shipped tile (`--fine`):

| max_splits | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | min–max | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|
| 32 | 1386 (+13.2 %) | 1381–1390 | 1373 | 225 (+11.8 %) | 223–225 | ok 3.9e-03 / 2.3e-03 |
| 36 | 1287 (+5.1 %) | 1284–1298 | 1277 | 214 (+6.3 %) | 213–218 | ok 3.9e-03 / 2.4e-03 |
| 38 | 1247 (+1.9 %) | 1242–1256 | 1240 | 208 (+3.3 %) | 208–209 | ok 3.9e-03 / 2.3e-03 |
| 39 | 1234 (+0.8 %) | 1229–1244 | 1223 | 210 (+4.1 %) | 209–210 | ok 3.9e-03 / 2.4e-03 |
| 40 | 1224 (+0.0 %) **(shipped)** | 1220–1234 | 1211 | 201 (+0.0 %) | 201–202 | ok 0.0e+00 / 2.3e-03 |
| 41 | 1210 (-1.1 %) | 1200–1220 | 1191 | 203 (+0.9 %) | 202–205 | ok 3.9e-03 / 2.4e-03 |
| 42 | 1949 (+59.2 %) | 1908–2002 | 1876 | 319 (+58.4 %) | 310–329 | ok 3.9e-03 / 2.3e-03 |
| 43 | 1876 (+53.2 %) | 1861–1889 | 1862 | 303 (+50.3 %) | 302–303 | ok 3.9e-03 / 2.4e-03 |
| 44 | 1855 (+51.5 %) | 1846–1869 | 1836 | 304 (+51.1 %) | 303–305 | ok 7.8e-03 / 2.4e-03 |
| 48 | 1770 (+44.6 %) | 1727–1800 | 1703 | 294 (+45.9 %) | 287–302 | ok 3.9e-03 / 2.4e-03 |
| 80 | 1262 (+3.1 %) | 1252–1267 | 1225 | 244 (+21.1 %) | 243–244 | ok 3.9e-03 / 2.3e-03 |
| 82 | 1238 (+1.2 %) | 1233–1242 | 1206 | 244 (+21.3 %) | 244–245 | ok 3.9e-03 / 2.3e-03 |

80 programs (40) and 82 (41) are one program per SM; 84 fall off. The sliding-window layers do not move with the bound
(21.3-21.6 us a call at every value). `SGLANG_VERIFY_SHARED_KV_MAX_SPLITS=41` is the only verify setting that reads
faster than shipped, by 14 us a visit (0.14 ms a cycle) in the pass above.

## Draft decode kernel

Tile sweep at the shipped 64 splits, 66 tiles (block_n 16-128, warps 2-16, stages 1-4, BLOCK_H 8 / 16 / 32), 53 fit;
fastest 14:

| block_n | warps | stages | block_h | 240,763 keys: us (vs shipped) | min–max | 32,731 keys: us (vs shipped) | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|---|
| 32 | 4 | 3 | 16 | 710 (-6.2 %) | 708–735 | 121 (-9.7 %) | ok 2.4e-04 / 1.7e-03 |
| 32 | 4 | 1 | 16 | 714 (-5.7 %) | 689–724 | 113 (-15.7 %) | ok 2.4e-04 / 1.7e-03 |
| 64 | 4 | 1 | 16 | 715 (-5.6 %) | 714–719 | 117 (-12.3 %) | ok 3.7e-09 / 1.7e-03 |
| 32 | 4 | 4 | 16 | 725 (-4.2 %) | 720–731 | 122 (-8.6 %) | ok 2.4e-04 / 1.7e-03 |
| 64 | 8 | 2 | 8 | 745 (-1.7 %) | 741–748 | 129 (-3.2 %) | ok 0.0e+00 / 1.7e-03 |
| 64 | 8 | 2 | 16 | 757 (+0.0 %) **(shipped)** | 745–759 | 134 (+0.0 %) | ok 0.0e+00 / 1.7e-03 |
| 128 | 8 | 1 | 16 | 774 (+2.2 %) | 769–792 | 134 (-0.0 %) | ok 2.4e-04 / 1.7e-03 |
| 128 | 16 | 1 | 16 | 795 (+5.0 %) | 792–804 | 133 (-0.1 %) | ok 2.4e-04 / 1.7e-03 |
| 64 | 8 | 1 | 16 | 817 (+7.9 %) | 813–825 | 135 (+1.4 %) | ok 0.0e+00 / 1.7e-03 |
| 16 | 4 | 4 | 16 | 818 (+8.0 %) | 814–828 | 132 (-1.1 %) | ok 2.4e-04 / 1.7e-03 |
| 16 | 4 | 3 | 16 | 827 (+9.2 %) | 811–838 | 131 (-2.3 %) | ok 2.4e-04 / 1.7e-03 |
| 64 | 4 | 2 | 16 | 861 (+13.6 %) | 843–866 | 146 (+9.3 %) | ok 3.7e-09 / 1.7e-03 |
| 16 | 2 | 1 | 16 | 868 (+14.6 %) | 859–877 | 133 (-0.3 %) | ok 2.4e-04 / 1.7e-03 |
| 32 | 8 | 3 | 16 | 871 (+15.0 %) | 870–888 | 141 (+5.8 %) | ok 2.4e-04 / 1.7e-03 |

128 keys fits only at one stage; BLOCK_H 32 overflows. `num_stages` and BLOCK_H are literals in
`_decode_grouped_att_m_fwd` (`num_stages = 2`, `_GROUPED_BLOCK_H = 16`), so of this table only block_n and warps are
reachable from the environment, and at `num_stages` 2 the shipped 64 x 8 is the best pair (32 x 4 at 2 stages is
+74 %).

Split count (`--fine`), relative to the shipped configuration in all three tables. Shipped tile (64 x 8, 2 stages,
BLOCK_H 16) -- reachable with `GEMMA_KV_SPLITS`:

| splits | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | sliding-window layer (1,023 keys): us | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|
| 32 | 739 (-2.7 %) | 734–742 | 733 | 119 (-10.5 %) | 22.4 | ok 2.4e-04 / 1.7e-03 |
| 36 | 700 (-7.8 %) | 697–704 | 690 | 116 (-12.6 %) | 22.5 | ok 4.9e-04 / 1.7e-03 |
| 38 | 679 (-10.5 %) | 672–680 | 675 | 114 (-14.7 %) | 22.6 | ok 2.4e-04 / 1.7e-03 |
| 40 | 675 (-11.1 %) | 671–681 | 659 | 110 (-17.4 %) | 22.6 | ok 2.4e-04 / 1.7e-03 |
| 41 | 659 (-13.1 %) | 654–664 | 651 | 112 (-15.9 %) | 22.6 | ok 2.4e-04 / 1.7e-03 |
| 42 | 972 (+28.1 %) | 939–1010 | 931 | 110 (-17.2 %) | 22.6 | ok 2.4e-04 / 1.7e-03 |
| 44 | 1004 (+32.3 %) | 989–1021 | 969 | 164 (+23.1 %) | 22.7 | ok 2.4e-04 / 1.7e-03 |
| 64 | 759 (+0.0 %) **(shipped)** | 749–767 | 746 | 133 (+0.0 %) | 23.2 | ok 0.0e+00 / 1.7e-03 |
| 80 | 690 (-9.1 %) | 682–697 | 664 | 130 (-2.7 %) | 23.6 | ok 2.4e-04 / 1.7e-03 |
| 82 | 670 (-11.7 %) | 667–675 | 657 | 130 (-2.2 %) | 23.5 | ok 2.4e-04 / 1.7e-03 |

32 keys x 4 warps, 3 stages (needs the `num_stages` literal changed):

| splits | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | sliding-window layer (1,023 keys): us | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|
| 32 | 712 (-6.2 %) | 706–718 | 700 | 108 (-19.1 %) | 14.5 | ok 2.4e-04 / 1.7e-03 |
| 36 | 672 (-11.4 %) | 663–677 | 665 | 103 (-22.7 %) | 14.8 | ok 2.4e-04 / 1.7e-03 |
| 38 | 648 (-14.6 %) | 643–649 | 640 | 104 (-21.7 %) | 14.8 | ok 2.4e-04 / 1.7e-03 |
| 40 | 650 (-14.3 %) | 637–661 | 631 | 100 (-24.8 %) | 14.8 | ok 2.4e-04 / 1.7e-03 |
| 41 | 628 (-17.3 %) | 622–637 | 620 | 98 (-26.3 %) | 15.0 | ok 2.4e-04 / 1.7e-03 |
| 42 | 954 (+25.7 %) | 921–993 | 908 | 99 (-25.9 %) | 14.9 | ok 2.4e-04 / 1.7e-03 |
| 44 | 982 (+29.3 %) | 965–1000 | 948 | 161 (+20.9 %) | 15.0 | ok 2.4e-04 / 1.7e-03 |
| 64 | 731 (-3.7 %) | 725–738 | 713 | 122 (-8.3 %) | 15.8 | ok 2.4e-04 / 1.7e-03 |
| 80 | 658 (-13.3 %) | 650–675 | 626 | 117 (-12.0 %) | 16.2 | ok 4.9e-04 / 1.7e-03 |
| 82 | 644 (-15.1 %) | 636–660 | 634 | 118 (-11.5 %) | 16.4 | ok 2.4e-04 / 1.7e-03 |

Shipped tile at BLOCK_H 8 (needs the BLOCK_H literal changed):

| splits | 240,763 keys: us (vs shipped) | min–max | stage 1 alone | 32,731 keys: us (vs shipped) | sliding-window layer (1,023 keys): us | output: max abs vs shipped / rel-L2 vs fp64 |
|---|---|---|---|---|---|---|
| 32 | 719 (-5.3 %) | 713–724 | 707 | 115 (-13.5 %) | 19.2 | ok 2.4e-04 / 1.7e-03 |
| 36 | 684 (-9.9 %) | 680–687 | 678 | 113 (-15.1 %) | 19.4 | ok 4.9e-04 / 1.7e-03 |
| 38 | 664 (-12.5 %) | 658–668 | 656 | 112 (-16.3 %) | 19.6 | ok 2.4e-04 / 1.7e-03 |
| 40 | 661 (-12.9 %) | 655–665 | 648 | 108 (-19.2 %) | 19.4 | ok 2.4e-04 / 1.7e-03 |
| 41 | 648 (-14.6 %) | 642–656 | 635 | 109 (-17.8 %) | 19.4 | ok 2.4e-04 / 1.7e-03 |
| 42 | 950 (+25.1 %) | 919–983 | 911 | 108 (-18.8 %) | 19.5 | ok 2.4e-04 / 1.7e-03 |
| 44 | 980 (+29.2 %) | 966–994 | 948 | 160 (+20.1 %) | 19.6 | ok 2.4e-04 / 1.7e-03 |
| 64 | 738 (-2.8 %) | 731–746 | 719 | 129 (-3.1 %) | 20.1 | ok 0.0e+00 / 1.7e-03 |
| 80 | 676 (-10.9 %) | 670–686 | 654 | 127 (-4.6 %) | 20.6 | ok 2.4e-04 / 1.7e-03 |
| 82 | 659 (-13.1 %) | 655–668 | 639 | 128 (-4.2 %) | 20.5 | ok 2.4e-04 / 1.7e-03 |

At 32,731 keys 42 splits behaves as 41 (the kernel rounds a split to 32 keys, 41 are active). 80 / 82 splits are two
full waves: as good as one wave at depth, worse at 32K.

## Guards

- **Sliding-window layers** (the same settings govern 50 + 15 visits a cycle): verify 20.8-21.6 us at every split bound;
  decode 23.2 us shipped, 22.6 at 40 splits, 15.0 with the 32 x 4 / 3-stage tile.
- **Fragmented slot table** (a random permutation of the pool instead of the served 1..N): shipped verify 1251 us,
  41 splits 1225; shipped decode 792 us, 32 x 4 / 3 stages / 40 splits 646. Same ranking, 1-4 % slower.

## Applying a candidate (nothing was applied)

| candidate | how | per call, 240,763 keys | per cycle |
|---|---|---|---|
| A: decode 40 splits | `GEMMA_KV_SPLITS=40` (env of the preset, becomes `--triton-attention-num-kv-splits 40`) | 759 -> 675 us | 0.43 ms |
| A': decode 41 splits | `GEMMA_KV_SPLITS=41` | 759 -> 659 us | 0.51 ms |
| B: A' + lighter tile | `SGLANG_TRITON_DECODE_GROUPED_BLOCK_N=32 SGLANG_TRITON_DECODE_GROUPED_NUM_WARPS=4 GEMMA_KV_SPLITS=41` and `num_stages = 2` -> `3` in `_decode_grouped_att_m_fwd` (`python/sglang/kernels/ops/attention/decode_attention.py`, the CUDA default above the `_is_hip` branch; env-gate it) | 759 -> 628 us, sliding 23.2 -> 15.0 us | 0.78 ms |
| C: verify 41 splits | `SGLANG_VERIFY_SHARED_KV_MAX_SPLITS=41` | 1224 -> 1210 us | 0.14 ms |

B's tile without the stage change is a regression (+74 %), so the two must land together. The flag in A also sizes
the plain-decode step and every Triton decode buffer; it does not reach the verify kernel (its bound is the env in C).

## Not reproduced faithfully

- **Verify slot table values.** The hook's one value dump for the verify graph fired during the prefill, against a
  buffer the verify had not filled yet. The table is taken as sequential from the draft's dump of the same request
  (above) and from the code (both fill from the request's `req_to_token` row); the fragmented-table guard bounds the
  error.
- **Tensor contents** are random (q scaled so logits have std ~2.3); the kernels have no data-dependent control flow.
- **One GPU, one kernel in a loop.** In the server both ranks run at once and each visit sits among ~1,850 other
  launches a cycle. Stage 1 alone lands +2 % (verify) and -6 % (draft decode) from the profile-implied visit times, so
  absolute savings carry that error; relative ones should transfer.
- **Depths** are the served ones, 240,763 and 32,731 keys, not 250,000 / 32,000.
- **Not swept:** 256-key tiles on the 64-row verify tile (each compile takes minutes and 128 keys already overflows
  shared memory); the verify row padding (6 rows run as 8, a quarter of each dot is padding) and the fp32 P.V dot are
  kernel structure, not tile parameters.
- **Bench bug, fixed before any number here:** the first smoke run freed scratch buffers a CUDA graph still pointed
  at, produced impossible timings and one `Xid 31` (MMU fault, pid of the bench) in dmesg. The graph-replay equality
  check in every row exists because of it.

## Files

- `tile_sweep.py` -- the bench (`--out results.json`; `--fine --out results-fine.json`; `--quick` smoke). Run with
  `source scripts/common.sh && activate_conda && setup_nvidia_env`, `unset CUDA_VISIBLE_DEVICES`,
  `PYTHONNOUSERSITE=1`, and `TRITON_CACHE_DIR` on a tmpfs; main sweep 13 min, fine pass 10 min.
- `results.json`, `results-fine.json` -- every row: configuration, median / min / max, calls, output checks, overflow
  messages, `sigcheck`.
- `make_tables.py` -- the tables above from the two JSON files.
- `capture_hook/sitecustomize.py`, `server-capture-rank0.jsonl`, `server-capture-rank1.jsonl`,
  `capture-request-250k.json` -- the capture and what it recorded
  (`GEMMA_TILE_CAPTURE_DIR=<dir> PYTHONPATH=capture_hook scripts/launch.sh gemma4-31b --port 23334`).

## Served A/B of the split count (MTP default, natural prompts, cold; `served-ab.log`)

| `GEMMA_KV_SPLITS` | tok/s at 1K / 32K / 260K | cycles for 256 tokens at 260K |
|---|---|---|
| 64 (shipped) | 166.2 / 166.8 / 76.3 | 90 |
| 40 | 166.4 / 166.9 / 77.2 | 90 |
| 64 again | 166.3 / 165.6 / 75.8 | 90 |
| 41 | 166.3 / 166.5 / 100.4 | 70 (another accepted path: not comparable) |

40 splits reads +1.5 % at 260K against a 0.7 % spread between the two shipped runs, as the kernel bench predicted
(0.43 ms of a 36.7 ms cycle), and nothing at 1K or 32K. Not shipped: the gain is at the edge of the noise and the
switch also moves the plain decode step, which was not measured. Parked.
