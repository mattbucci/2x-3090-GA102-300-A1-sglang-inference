# Inkling-2-Mini: prefill CUDA graphs with more than one slot (issue #37, 2026-12-02)

Tree `/home/letsrtfm/sglang-main-1129` (upstream main 884b0b9 + inkling2-main 001-009), 2x3090, TP=2, fp8 e5m2 KV,
DSpark on, `INKLING_TEAM=32` unless a row says otherwise. Nothing is committed; `scripts/launch.sh` is untouched.

## Verdict

- **One request slot at team size: default on.** It needs no tree change, only flags: the one-slot preset's prefill
  graph flags plus `--cuda-graph-config {"prefill":{"full_prefill_max_req":1}}`. Upstream captures a full prefill
  graph for `min(chunked_prefill_size // 512, slots)` request slots unless told otherwise, 8 at team size, and that
  8-request capture is what failed. With one request slot a batch of one request and at most 256 tokens replays a
  graph and every other batch runs eager. Follow-up first token 106-126 -> 29-79 ms alone (2-96 tokens prefilled,
  10K-140K prefix), 210-218 -> 127-153 ms beside 15 decoding requests; KV pool unchanged; throughput unchanged; its
  prefill rows are bit-identical to the one-slot preset's.
- **One gate does not pass as written, on the new setting and on the shipped one-slot default alike**: graph
  on vs off gives 0 of 24 identical greedy chats one at a time. The graph pads an extend to its token bucket, and the
  padded forward is a different numeric path: a cold extend that fills its bucket is bit-identical to eager (27 of 27),
  a padded one mostly is not (5 of 30). The size of the difference is that of the eager path against itself under a
  different batching (table below). If byte-identity with eager is the bar, this is opt-in and the one-slot default
  fails the same bar; the proposed launch.sh change is one character away from either.
- **Several request slots (the tree change here, device-built block tables): opt-in**, switch off by default. It
  captures and is at least as fast everywhere, but it only adds something when several small follow-ups land in one
  prefill batch (4 at once: 145 -> 119 ms), and the two recorded fan-out evals had no such batch.
- **Buckets past 256 tokens: null.** A 512 bucket is slower than eager for a 330-361-token extend, a 1024 bucket
  ties at 726-757.

## What was built

1. Flags only (arm `team32-bs1`): `--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64 128 256
   --cuda-graph-max-bs-prefill 1 --cuda-graph-config {"prefill":{"full_prefill_max_req":1}}`.
2. Tree change (`multi-slot-prefill-graphs.diff`, 2 files, arm `team32-multi8`), behind
   `SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1` (default off):
   - `inkling2_rel_bias_ampere.py`: `fixed_blocks` accepts several sequences. `_multi_block_tables` builds
     (block_seq, block_q0) from the device `q_len` (cumsum + searchsorted, once per forward and block size): sequence s
     takes `cdiv(q_len[s], block_m)` consecutive blocks of a grid of `n + (T - n) // block_m` blocks, the left-over
     blocks land past `q_len` where the grouped kernel already returns. Tile and split count are chosen as for one
     request filling the bucket, so one request alone runs the single-slot graph's kernel configuration.
   - `inkling2_attn_ampere.py`: a capture forward of the full prefill graph with more than one request takes that
     path when the switch is on. Switch off, every path is the code it was (the capture still fails, see boot table).
   - Eager batches are untouched in both states.
3. `test_multi_slot_fixed_grid.py` (kernel level, serving shapes: 12 / 4 heads, head dim 128, extent 1024, int32
   slot tables, bf16 and fp8 e5m2 KV): device tables against the fp32 reference 1.4e-3; against the host-list tables
   with the same tile bit-identical; captured as `[T, 0, ..., 0]` and replayed after rewriting lengths and rails in
   place == the same call eager, 8 slots, buckets 8 / 64 / 256; one request alone in the 8-slot grid costs the
   single-slot grid's time (0.339 vs 0.338 ms at bucket 1, 9.20 vs 9.15 ms at 256, 130K keys). Output
   `test_multi_slot_fixed_grid.log`. The tree's four existing rel-bias tests still pass.

## 1. Boot (rank 0; both ranks alike)

| arm | prefill graph capture | graph memory | KV pool (max_total_num_tokens) | GPU memory left after boot | nvidia-smi after the suite |
|---|---|---|---|---|---|
| team32-off (as shipped) | none | - | 369,218 | 2.12 GB | 22,766 MiB |
| team32-fail: the one-slot preset's graph flags at team size, switch off | fails: `Cannot copy between CPU and CUDA tensors during CUDA graph capture` at the host-list block table, server exits after 35 s | - | - | - | - |
| team32-bs1: one request slot | 3.8 s, buckets 1..256 | 0.48 GB | 369,218 | 1.92 GB | 22,968 MiB |
| team32-multi8: 8 request slots, switch on | 3.7 s | 0.49 GB | 369,218 | 1.90 GB | 22,984 MiB |
| one-slot (preset as shipped) | 3.6 s | 0.30 GB | 546,858 | 4.78 GB (4.99 without) | - |

The pool is sized before capture, so the graphs come out of the headroom, not the pool. Server ready 40-60 s after
launch in every arm.

## 2. Follow-up turn cost

One request at a time, `measure_extend_cost.py` as specified (median of 5, ms; cache hit verified in every cell). A
hit lands on a 64-token state snapshot, so the tokens actually prefilled are not the suffix asked for:

| prefix | suffix asked | tokens prefilled | team32-off | team32-bs1 | team32-multi8 | one-slot off | one-slot (shipped) |
|---|---|---|---|---|---|---|---|
| 10,724 | +1 | 36 | 109 | **43** | 41 | 107 | 43 |
| 10,784 | +64 | 96 | 106 | **62** | 61 | 106 | 62 |
| 10,934 | +256 | 246 | 108 | **85** | 84 | 108 | 84 |
| 35,077 | +1 | 5 | 110 | **29** | 27 | 110 | 29 |
| 35,137 | +64 | 65 | 110 | **68** | 66 | 109 | 68 |
| 35,287 | +256 | 215 | 112 | **99** | 97 | 113 | 99 |
| 140,226 | +1 | 2 | 126 | **42** | 40 | 124 | 39 |
| 140,285 | +64 | 61 | 125 | **79** | 79 | 127 | 78 |
| 140,436 | +256 | 212 | 170 | **164** | 160 | 172 | 163 |

Team size costs a single follow-up nothing against one slot, with or without graphs.

Several follow-ups released together, each on its own primed 10.7K prefix (`concurrent_followups.py`, per-request TTFT
p50 / p90 / max, ms, 5 rounds):

| at once | tokens prefilled each | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|
| 4 | 44-45 | 212 / 218 / 219 | 145 / 149 / 149 | 119 / 130 / 132 |
| 4 | 104-107 | 213 / 214 / 215 | 170 / 170 / 171 | 166 / 168 / 169 |
| 16 | 44-45 | 297 / 322 / 330 | 286 / 312 / 318 | 233 / 268 / 273 |
| 16 | 106-107 | 451 / 466 / 473 | 406 / 496 / 502 | 450 / 498 / 502 |

The same while 15 other requests decode (the fan-out shape; 10 rounds):

| at once | tokens prefilled each | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|
| 1 | 44-45 | 210 / 213 / 216 | 153 / 154 / 154 | 150 / 151 / 156 |
| 1 | 104-107 | 218 / 221 / 222 | 127 / 178 / 179 | 126 / 128 / 178 |
| 4 | 44-45 | 222 / 231 / 236 | 225 / 227 / 228 | 202 / 203 / 246 |
| 4 | 104-107 | 246 / 248 / 249 | 249 / 253 / 254 | 251 / 253 / 254 |

A burst arrives as one request, then the rest in one batch. With one slot the first replays a graph and the rest run
eager; with 8 slots the rest replay too when they sum to at most 256 tokens (4 x 45 does, 4 x 105 and 16 x 45 do not).

How much of a real fan-out this reaches, from the server logs of the two recorded evals (`/var/tmp/up1129/c50/
fanout-server.log`, `c31/fanout-fp8-server.log`): 293 and 681 prefill batches, 87 % and 90 % of them one request;
59 and 139 (20 % each) hold at most 256 tokens, **every one of those a single request**; median batch 663 and 584
tokens. So one request slot covers every batch the 1..256 buckets can serve there, and four fifths of the batches are
out of reach of this lever at any slot count. The eval's p90 first token (1.1-1.5 s) is those larger batches.

## 3. Fan-out shape (total output tok/s)

| test | n | team32-off | team32-bs1 | team32-bs1, repeat on the same boot | team32-multi8 | team32-off, second boot |
|---|---|---|---|---|---|---|
| conc.py | 16 | 679 | 662 | 669 | 674 | 691 |
| conc.py | 24 | 1,098 | 1,101 | 1,088 | 1,099 | 1,099 |
| conc.py | 31 | 1,254 | 1,240 | 1,244 | 1,251 | 1,247 |
| conc_ctx.py 8000 | 16 | 780 | 760 | 801 | 788 | 776 |
| conc_ctx.py 8000 | 24 | 890 | 868 | 877 | 883 | 879 |
| conc_ctx.py 8000 | 31 | 200 (cached 0.46) | 325 (0.73) | 672 (0.96) | 170 (0.34) | - |

No regression: every graph cell sits inside the spread of the two eager boots and the same-boot repeat (about
2.5 %). The 31 x 12K cell does not measure decode on any arm: 31 x 11,949 tokens is the whole 369K pool, the primed
prefixes are evicted and the pass re-prefills (the cached fraction is printed by the script).

## 4. Correctness

Greedy chats, 8 fixed three-turn conversations (`greedy_gate.py`: 24 requests, fixed histories, 96 tokens each),
identical texts out of 24:

| comparison | one at a time | 8 at once |
|---|---|---|
| eager, same boot repeat / second boot | 24 / 24 | 9 / 3 |
| one-slot graph, same boot repeat / second boot | 24 / 24 | 1 / 3 |
| 8-slot graph, same boot repeat / second boot | 24 / 24 | 0 / 1 |
| eager vs one-slot graph | **0** | 1, 0 |
| eager vs 8-slot graph | **0** | 0, 1 |
| one-slot preset: graphs off vs on (shipped) | **0** | - |

Eight at once has no floor to compare against: the eager server agrees with itself on 3 to 9 of 24. One at a time
every arm is deterministic across repeats and boots, and graph on differs from graph off on every chat.

Why, at the prefill row itself (`prefill_row_gate.py`: raw-text `/generate`, the first token's top-5
log-probabilities, 32 requests of 4-95 new tokens, 13 of them cache hits; rows whose best token holds >= 0.9 are
"sure", the rest "open"):

| comparison, one request at a time | bit-identical rows | max TV, sure rows | max TV, open rows | best token changed |
|---|---|---|---|---|
| each arm against its repeat and its second boot | 32 / 32 | 0 | 0 | 0 |
| one-slot preset graph vs team32-bs1 graph | 32 / 32 | 0 | 0 | 0 |
| one-slot preset eager vs team32-off | 32 / 32 | 0 | 0 | 0 |
| graph arms, requests in reverse order (six boots) | 32 / 32 | 0 | 0 | 0 |
| eager, requests in reverse order (three boots) | 28 / 32 | 0.016 | 0.046 | 0 |
| eager vs one-slot graph (team size and one-slot preset alike) | 3 / 32 | 0.025 | 0.203 | 1 |
| eager vs 8-slot graph | 4 / 32 | 0.025 | 0.203 | 1 |
| one-slot graph vs 8-slot graph | 15 / 32 | 0.004 | 0.002 | 0 |
| eager, one at a time vs 8 texts in one call | 3 / 32 | 0.033 | 0.131 | 1 |

| comparison, 8 texts in one call | bit-identical rows | max TV, sure | max TV, open | best token changed |
|---|---|---|---|---|
| eager, repeat / second boot | 13, 24 / 32 | 0.033 | 0.091 | 0, 1 |
| one-slot graph, repeat / second boot | 24, 24 / 32 | 0.013 | 0.077 | 1, 0 |
| 8-slot graph, repeat / second boot | 20, 29 / 32 | 0.024 | 0.083 | 0, 1 |
| eager vs one-slot graph (two pairs) | 24, 10 / 32 | 0.025 | 0.091 | 0, 1 |
| eager vs 8-slot graph (three pairs) | 15, 9, 17 / 32 | 0.014 | 0.091 | 0 |

Cold extends of an exact token count (`bucket_exact_gate.py`, 3 texts a size, eager vs one-slot graph):

| tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 3 | 5 | 6 | 7 | 12 | 20 | 24 | 48 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bit-identical of 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 0 | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| max TV | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | .020 | .026 | .030 | .001 | .002 | .056 | .077 | .095 | .040 | .001 |

Bucket-sized: 27 / 27 bit-identical against eager for the one-slot graph, the 8-slot graph, and between the two.
Padded: 5 / 30, 8 / 30, and 16 / 30 between the two graphs.

Reading:
- A graph replay computes exactly what the eager prefill computes when the shapes are the same. The differences
  appear only when the bucket pads the extend, so a real row's result depends on how many rows the forward holds.
  The eager path has the same property between batchings (one at a time against 8 in a call: 0.13 TV, one best
  token), and at one request it even moves with the order of requests (4 of 32 rows), which the graph arms do not.
- The team-size one-slot graph is the shipped one-slot graph, row for row. `patches/inkling2-main/README.md` says of
  003 "Greedy chat byte-identical to the eager boot"; on this base that no longer holds (0 of 24 here, one-slot
  preset on vs off).
- The 8-slot graph differs from the one-slot graph by at most 0.004 TV on padded extends and not at all on
  bucket-sized ones.
- Graph replays leak nothing from the previous request (reverse order: 32 / 32 in all six graph boots checked;
  28 / 32 in all three eager boots checked).

Logs (`*-boot-and-batches.json`): 0 tracebacks and 0 error lines in every arm that booted; no "unguided" line; the
only "falling back" line is `FABRIC handle export failed ... falling back to POSIX fd transport` at graph capture, on
the eager arm too (4 lines; 6 with prefill graphs). Graph coverage per phase is in `summary-tables.md`: in the turn
bench 48 of 48 batches of at most 256 tokens replay a graph on both graph arms; released together, 24 of 30
(one slot) and 33 of 33 (8 slots, 8 of them multi-request).

`validate_capabilities.py --port 23334`: 4 of 5 on every arm, the eager one and the shipped one-slot preset
included (basic, tool call, thinking, vision pass). The fifth is the video probe, which this model's server answers
with HTTP 400 `unsupported content part type: 'video_url'`; the script exits 1 on all of them for that reason.

## Exploratory: graph buckets to 1024 (one request slot)

Capture 4.5 s, 0.70 GB a rank, 1.83 GB left, pool unchanged.

| prefix | tokens prefilled | bucket | eager | graph |
|---|---|---|---|---|
| 10.8K | 96 | 128 | 105 | 63 |
| 11.0K | 361 | 512 | 114 | 130 |
| 11.4K | 757 | 1024 | 197 | 199 |
| 35.1K | 65 | 128 | 107 | 68 |
| 35.4K | 330 | 512 | 125 | 154 |
| 35.8K | 726 | 1024 | 235 | 229 |
| 10.7K beside 15 decoders | 371 | 512 | 223 | 239 |
| 10.7K beside 15 decoders | 767 | 1024 | 262 | 262 |

The eager forward carries about 100 ms of launch overhead whatever the size; past 256 tokens the kernels are the
cost and padding to the next bucket gives the saving back. conc_ctx 16 / 24 read 719 / 843 against 776 / 879 on that
boot (cached 0.98 / 0.99, so not a clean decode read). Not pursued.

## Recommended launch.sh change

`launch-sh-recommended.diff` (applies with `patch -p1` from the repo root; checked on a scratch copy with `DRY_RUN=1`:
the one-slot argv is unchanged, `INKLING_TEAM_PREFILL_GRAPH=0` gives today's team argv, `1` and `8` give the argv
these arms booted with). Inside the `INKLING_TEAM` block of the `inkling2-mini` preset, replace the `CUDA_GRAPH=` line:

```bash
                INK_PG="--cuda-graph-backend-prefill full --cuda-graph-bs-prefill 1 2 4 8 16 32 64 128 256 --cuda-graph-max-bs-prefill 1 --cuda-graph-config"
                case "${INKLING_TEAM_PREFILL_GRAPH:-1}" in
                    0) INK_PG="--cuda-graph-backend-prefill disabled" ;;
                    1) INK_PG="$INK_PG {\"prefill\":{\"full_prefill_max_req\":1}}" ;;
                    *) export SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1
                       INK_PG="$INK_PG {\"prefill\":{\"full_prefill_max_req\":$INKLING_TEAM_PREFILL_GRAPH}}" ;;
                esac
                CUDA_GRAPH="--cuda-graph-max-bs-decode $INKLING_TEAM $INK_PG"
```

plus the comment update in the diff. To ship it opt-in instead, write `:-0`. Values above 1 need the tree change
(`multi-slot-prefill-graphs.diff`, a candidate `patches/inkling2-main/010`); values 0 and 1 do not. Until launch.sh
changes, the same boots come from `boot.sh` (`_ENV_CUDA_GRAPH` + `OVERRIDE_ARGS`).

## Not verified

- The omp fan-out eval itself (24 agents) was not run on any arm: its resolve rate and its own first-token
  percentiles with the graphs on are unmeasured. The coverage figure above is from the two recorded eval logs.
- No quality instrument (MMLU, HumanEval, needle) was run. The 11-28 gate that covered the one-slot graphs was on the
  previous base; with the graph path no longer byte-identical to eager, it has not been repeated on this one.
- Which kernel makes a row depend on the forward's row count was not traced (GEMV is off on sm_86, the activation
  scales are per row), nor why the eager path moves with request order at one request.
- Multi-request graph batches were exercised only as they happened to form (4 to 16 a phase, 62 over the 8-slot
  boots); their rows sit inside the eager batch-to-batch spread, but a multi-request batch has no exact reference at
  the server (the eager batch picks its own tile and split count). The exact evidence for them is the kernel test.
- Slot counts other than 1 and 8, bf16 KV at the server (kernel test only), plain decode (`SPEC_DECODE=0`), images in
  a graph batch, LoopCD, and anything longer than a 6-minute suite per boot.
- Memory headroom under a real fan-out: 1.9 GB is left after boot against 2.1 GB, and the suites peaked 0.2 GB
  higher (22,968 against 22,766 MiB); no allocation failed here.

## Files

- `multi-slot-prefill-graphs.diff`, `tree-backups/` (the three files backed up before the first edit;
  `triton_backend.py` was not changed), `test_multi_slot_fixed_grid.py` / `.log`, `launch-sh-recommended.diff`.
- `boot.sh <arm>`, `stop.sh`, `suite.sh <arm> [phases]`, `bigturns.sh`, `summarize.py`, `compare_all.sh`, `logscan.py`.
- Instruments: `concurrent_followups.py`, `greedy_gate.py` + `compare_greedy.py`, `prefill_row_gate.py` +
  `compare_rows.py`, `bucket_exact_gate.py`.
- Per arm: `<arm>-turns.json`, `-followups-sync.json`, `-followups-bg15.json`, `-conc.log`, `-conc-ctx.log`,
  `-greedy.json`, `-rows.json`, `-exact.json`, `-capabilities.json`, `-boot-and-batches.json`. Arms: `team32-off`,
  `team32-bs1`, `team32-multi8`, `one-slot`, `one-slot-off`; `.r2` = second boot (gates only), `.x` = the exact-size
  boots, `team32-bs1.b1024` / `team32-off.big` = the bucket exploration.
- Tables and comparisons as generated: `summary-tables.md`, `greedy-comparisons.txt`, `rows-comparisons.txt`,
  `exact-comparisons.txt`.
- Server logs: `/var/tmp/ink-prefill-graph-1202/` (3 MB, not in the repo).

## Fan-out eval at team size with the new default (2026-12-02, `fanout-eval.log`)

`evals/fanout/run_fanout.py`, `INKLING_TEAM=32` as shipped (prefill graphs for one request slot), two runs:
24 / 24 resolved both times, every request HTTP 200, no tracebacks; wall 405 s and 364 s (all agents done at 344 s
and 298 s). The four runs without prefill graphs on 2026-11-29 read 423-525 s (all done at 314-496 s). The eval's
run-to-run spread is as large as the difference, so this confirms no harm and does not size a gain.
