# gemma4-31b: draft-only top-pages KV read for the MTP assistant (2026-12-02)

`SGLANG_MTP_DRAFT_TOPK_PAGES` (0 / unset = off, the default) makes the assistant's one full-attention layer read
the K best-scoring pages of the target KV (Quest bounding-box score against the GQA-averaged query, first and
last complete page forced, plus the partial tail page) instead of every committed key, inside the existing
draft CUDA graph. Applied to the serving tree `/data/sglang-rebase-v0523`, switch off by default, nothing
committed, `scripts/launch.sh` untouched. Served on `scripts/launch.sh gemma4-31b --port 23334` (TP=2, 262K,
fp8 e5m2 KV, MTP default), natural prompts, cold, 256 greedy tokens.

## Verdict

**Ship candidate at 256 pages of 64 keys, one selection per cycle (`SGLANG_MTP_DRAFT_TOPK_PAGES=256`, the
other three variables at their defaults), as an opt-in. Not ready to be a preset default.**

- **Cycle time: -9.3 % at 255-258K, -5.7 % at 131K** (37.4 -> 33.9 ms and 29.1 -> 27.4 ms), on two boots per
  arm that agree to 0.03 ms, and again on a separate 8-question sample (-9.5 % / -5.5 %). The kernel bench
  predicted 3.19 ms and 1.62 ms a cycle; served is 3.47 and 1.67.
- **Accepted tokens per cycle: unchanged within what the sample resolves** (16 questions, pooled cycles 1175
  against 1173 off; per depth 0.987x at 131K, 1.011x at 250K; the sample cannot see a change under about 4 %).
  Net **tok/s x1.12 at 250K (every question faster, 1.05-1.23), x1.05 at 131K (0.85-1.16: single questions
  can be slower, their accepted path changes)**.
- **64 pages** saves a little more per cycle (-10.4 % / -6.2 %) but took 6 of 8 questions through more cycles
  at 250K (pooled acceptance 0.951x), so its tok/s gain is half of 256's there (x1.06). **512 pages** is
  dominated by 256 (-8.9 % / -4.4 %, acceptance the same). **`RESELECT=5`** is a null: four more selections
  cost 0.5 ms a cycle at every depth and acceptance did not improve on the one prompt measured.
- **Why not a default yet:**
  1. With selection active the greedy text is **not** the off arm's text on most requests (2 of 16 identical at
     depth, 256 pages). Every difference starts after the accepted path changed and never before
     (path sensitivity, 55 of 55 differing requests; see "Quality gate"), and the same model's plain decode
     differs from MTP-off on 8 of 8 mid prompts with no change of mine involved. So it is the known
     "text depends on which tokens were verified together" property, not a leak, but it means the usual
     depth gates (needle, 256K reasoning probe, tool-use ladder) have to run on this arm before a flip. None ran.
  2. While the switch is on and the prefix is below `MIN_KEYS` the graph still executes the selection and
     discards it: **+0.12-0.16 ms a cycle (+0.6-0.8 %) at 1K and 32K**. 60 % of a selection is `torch.topk` +
     `torch.sort` (table below); a second captured graph for the dense case would remove the cost entirely.
  3. One passage, 20 prompts, batch size 1. No multi-request run, no agentic run.

## The earlier acceptance probe did act on the draft

The question was whether `--decode-topk-pages` really changed the draft's read in `/var/tmp/up1129/chain59`
(inferred there from differing cycle counts only). **It did; the probe was a valid acceptance probe.**

- Code: with both graph phases disabled `cuda_graph_fully_disabled()` is true, `_capture_cuda_graphs` returns
  early, and every draft cycle runs `draft_forward` eagerly through `TritonAttnBackend.forward_decode`. The 069
  block there is not gated on target / draft, `server_args.decode_topk_pages` resolves on the draft runner
  (checked: a flat attribute, 256 / 64 / `bbox`), and inside `_target_kv_pool_view` the K buffer it scores is
  the target's layer 59. The target itself never reaches `forward_decode` under MTP (prefill and verify are
  `forward_extend`), so the flag touched nothing else.
- Their logs agree: `draft_decode=0.00` capture time and `cuda graph: False` on every decode line of the four arms.
- Direct check today (`old069` arm: the same flags and prompt, plus a debug counter,
  `SGLANG_DECODE_TOPK_DEBUG=1`): the selection ran on the **DRAFT** backend, layer 59, `34037 keys before
  selection, 16309 handed to the kernel`, 0 calls on the target backend, and the request reproduced chain59's
  tk256 arm exactly (68 cycles, 3.87 accepted). `runs/old069-toppages-lines.log`.

What that probe could not show is acceptance to better than one prompt per depth; the 8-question sample below
puts 256 and 512 pages at parity and 64 pages 5 % down at 250K.

## What was built

Two files, 420 added lines, `draft-toppages.diff` (applies with `patch -p1` from `/data/sglang-rebase-v0523`
onto the backed-up files; verified: backups + diff == the tree as left).

| variable | default | meaning |
|---|---|---|
| `SGLANG_MTP_DRAFT_TOPK_PAGES` | 0 = off | pages kept, including the forced first and last complete page |
| `SGLANG_MTP_DRAFT_TOPK_PAGE_SIZE` | 64 | keys per page |
| `SGLANG_MTP_DRAFT_TOPK_MIN_KEYS` | 65536 | dense below this prefix (never below (pages + 2) x page) |
| `SGLANG_MTP_DRAFT_TOPK_RESELECT` | 1 | selections per cycle, spread over the 5 draft steps (5 = every step) |
| `SGLANG_MTP_DRAFT_TOPK_DEBUG` | 0 | after each draft loop, compare the kernel's key list with an independent reference (syncs; not for timing) |

- **Page representatives** (`mtp_draft_topk_prepare`, outside the graph, once a cycle after `kv_indices` is
  filled): min / max of K per page in two fixed `[4096, 2, 512]` bf16 buffers per rank (16 MiB), extended when a
  page completes, rebuilt in 64-page chunks on the 069-v2 rules (no state, fewer pages, shorter prefix, a jump of
  more than 4 pages) **and after every prefill or dense cycle** in place of v2's first-slot test, which needs a
  host read and misses a new request that shares its prefix slots. Rebuild: 4.3 ms at 240,763 keys, 2.4 ms at
  131K, 12 MiB of temporaries; steady state 11 us a cycle, 90 us when a page completes.
- **Selection** (`_mtp_draft_topk_select`, recorded in the graph, static shapes): one Triton launch scores all
  4096 page slots (slots past the complete pages get -inf, first and last complete page +inf, the page count is
  read from the device), `topk` + `sort`, expansion to key positions plus a 64-wide tail block, a gather of the
  slots, and a write of the effective indptr / indices into persistent buffers that the unchanged decode kernel
  reads. A device-side `dense` flag (short prefix or batch size != 1) selects the full slot table and length
  through `torch.where`. No host read of a tensor value anywhere in the captured path.
- **Step index**: `draft_forward` sets `backend.mtp_draft_step` before each of the 5 forwards; step 0 selects,
  later steps reuse the buffers.
- **TP=2**: each rank scores its own 2 KV heads and keeps its own pages; no communication added.
- Also added: a debug counter on the existing 069 path (`SGLANG_DECODE_TOPK_DEBUG=1`), used for the check above.

VRAM: free memory after boot 1805 / 1952 MiB with the switch on against 1825 / 1972 MiB off (20 MiB a rank);
after the 258K request 889 / 1036 against 911 / 1058.

## Served A/B (bench_long_context, one natural prompt per depth)

tok/s / accepted tokens per cycle / cycles for the 256 tokens / **cycle ms** (= 1000 / tok/s x accepted per cycle).
Actual input tokens 1,067 / 32,731 / 131,891 / 258,029. Arms in run order: off, on 256, off, on 256, then the rest.

| arm | 1K | 32K | 131K | 258K |
|---|---|---|---|---|
| off | 167.0 / 3.43 / 77 / **20.53** | 166.3 / 3.76 / 70 / **22.59** | 116.1 / 3.36 / 78 / **28.93** | 85.1 / 3.17 / 82 / **37.26** |
| on, 256 pages | 165.5 / 3.43 / 77 / **20.72** | 164.9 / 3.76 / 70 / **22.78** | 114.8 / 3.14 / 83 / **27.39** | 97.5 / 3.30 / 79 / **33.89** |
| off (2nd boot) | 166.0 / 3.43 / 77 / **20.65** | 164.8 / 3.76 / 70 / **22.80** | 115.0 / 3.36 / 78 / **29.21** | 84.6 / 3.17 / 82 / **37.48** |
| on, 256 pages (2nd boot) | 165.3 / 3.43 / 77 / **20.74** | 164.5 / 3.76 / 70 / **22.84** | 114.7 / 3.14 / 83 / **27.42** | 97.4 / 3.30 / 79 / **33.92** |
| on, 64 pages | 165.4 / 3.43 / 77 / **20.73** | 164.8 / 3.76 / 70 / **22.80** | 120.3 / 3.24 / 80 / **26.91** | 94.7 / 3.15 / 81 / **33.24** |
| on, 512 pages | 165.2 / 3.43 / 77 / **20.75** | 164.5 / 3.76 / 70 / **22.84** | 114.9 / 3.18 / 82 / **27.70** | 99.2 / 3.39 / 77 / **34.17** |
| on, 256 pages, RESELECT=5 | 161.2 / 3.43 / 77 / **21.27** | 161.0 / 3.76 / 70 / **23.34** | 112.7 / 3.14 / 83 / **27.90** | 89.3 / 3.04 / 84 / **33.99** |
| on, 256 pages, dense forced (MIN_KEYS=1e9) | 165.2 / 3.43 / 77 / **20.75** | 164.5 / 3.76 / 70 / **22.84** | 114.6 / 3.36 / 78 / **29.31** | 84.4 / 3.17 / 82 / **37.57** |
| on, 64 pages, MIN_KEYS=0 | 165.5 / 3.43 / 77 / **20.72** | 166.4 / 3.70 / 71 / **22.26** | | |
| pristine tree (backups restored for one boot) | 166.2 / 3.43 / 77 / **20.63** | 165.9 / 3.76 / 70 / **22.65** | 115.3 / 3.36 / 78 / **29.13** | 84.8 / 3.17 / 82 / **37.39** |

Cycle ms against the mean of the two off boots (their spread in brackets):

| arm | 1K | 32K | 131K | 258K |
|---|---|---|---|---|
| off, mean of 2 boots | 20.59 ms (0.12) | 22.70 ms (0.21) | 29.07 ms (0.28) | 37.37 ms (0.22) |
| pristine tree | +0.04 ms (+0.2 %) | -0.05 ms (-0.2 %) | +0.06 ms (+0.2 %) | +0.02 ms (+0.1 %) |
| on, 256 pages | +0.12 ms (+0.6 %) | +0.09 ms (+0.4 %) | **-1.68 ms (-5.8 %)** | **-3.48 ms (-9.3 %)** |
| on, 256 pages (2nd boot) | +0.15 ms (+0.7 %) | +0.14 ms (+0.6 %) | -1.65 ms (-5.7 %) | -3.45 ms (-9.2 %) |
| on, 64 pages | +0.14 ms (+0.7 %) | +0.10 ms (+0.5 %) | -2.16 ms (-7.4 %) | -4.13 ms (-11.0 %) |
| on, 512 pages | +0.16 ms (+0.8 %) | +0.14 ms (+0.6 %) | -1.37 ms (-4.7 %) | -3.20 ms (-8.6 %) |
| on, 256 pages, RESELECT=5 | +0.68 ms (+3.3 %) | +0.64 ms (+2.8 %) | -1.17 ms (-4.0 %) | -3.37 ms (-9.0 %) |
| on, 256 pages, dense forced | +0.16 ms (+0.8 %) | +0.14 ms (+0.6 %) | +0.24 ms (+0.8 %) | +0.20 ms (+0.5 %) |
| on, 64 pages, MIN_KEYS=0 | +0.12 ms (+0.6 %) | -0.43 ms (-1.9 %) | | |

Reading it: tok/s at 131K is flat for 256 pages (114.8 against 116.1) although the cycle is 5.8 % shorter,
because that one prompt's path took 83 cycles instead of 78; at 258K the path went the other way (79 against
82) and tok/s reads +14.8 %. One prompt per depth cannot separate the two effects, hence the next table.

## Acceptance sample at depth (8 questions on one passage, per depth)

`accept_probe.py`: the passage is prefilled once cold, then 8 different asks follow as cache hits on it (131,111
and 255,204 prompt tokens, 256 greedy tokens each). One boot per arm; off was run first and last.

| arm | 131K: cycles / accepted per cycle / mean tok/s / **mean cycle ms** | 250K: cycles / accepted per cycle / mean tok/s / **mean cycle ms** |
|---|---|---|
| off | 596 / 3.508 / 123.3 / **28.88** | 577 / 3.586 / 97.6 / **37.08** |
| off (2nd boot) | 596 / 3.508 / 122.7 / **29.02** | 577 / 3.586 / 97.5 / **37.13** |
| on, 256 pages | 601 / 3.464 / 129.9 / **27.28** | 574 / 3.624 / 108.9 / **33.55** |
| on, 64 pages | 603 / 3.461 / 130.4 / **27.10** | 609 / 3.411 / 103.0 / **33.23** |
| on, 512 pages | 593 / 3.518 / 130.7 / **27.60** | 584 / 3.538 / 106.6 / **33.77** |

Paired with off, question by question:

| arm | depth | accepted per cycle, pooled ratio | questions with more / equal / fewer cycles | tok/s, mean ratio (min .. max) | cycle ms, mean delta |
|---|---|---|---|---|---|
| off (2nd boot) | 131K | 1.000 | 0 / 8 / 0 | x0.995 (0.994 .. 0.996) | +0.14 ms (+0.5 %) |
| off (2nd boot) | 250K | 1.000 | 0 / 8 / 0 | x0.999 (0.997 .. 1.000) | +0.05 ms (+0.1 %) |
| on, 256 pages | 131K | 0.987 | 4 / 1 / 3 | x1.053 (0.849 .. 1.164) | -1.60 ms (-5.5 %) |
| on, 256 pages | 250K | 1.011 | 5 / 0 / 3 | **x1.118 (1.050 .. 1.229)** | **-3.53 ms (-9.5 %)** |
| on, 64 pages | 131K | 0.987 | 2 / 2 / 4 | x1.059 (0.869 .. 1.207) | -1.78 ms (-6.2 %) |
| on, 64 pages | 250K | 0.951 | 6 / 0 / 2 | x1.061 (0.927 .. 1.202) | -3.85 ms (-10.4 %) |
| on, 512 pages | 131K | 1.003 | 2 / 1 / 5 | x1.059 (0.863 .. 1.138) | -1.28 ms (-4.4 %) |
| on, 512 pages | 250K | 0.987 | 5 / 0 / 3 | x1.089 (1.035 .. 1.219) | -3.31 ms (-8.9 %) |

A single question moves by up to 16 cycles of ~72 between arms in either direction, so 8 questions resolve a
pooled acceptance change of about 4 % (1 sigma) per depth. Per-question rows: `tables-accept.md`.

## Correctness

| check | result |
|---|---|
| switch on, dense forced (`MIN_KEYS=1e9`) against off, the 4 bench prompts (1K-258K) + 8 short + 8 mid prompts | **20 / 20 texts identical, 20 / 20 per-cycle accept sequences identical** (the selection is recorded and executed, `where(dense)` picks the full table) |
| switch off against the pristine tree (backed-up files restored for one boot), same 20 prompts | 20 / 20 texts and accept sequences identical; cycle ms within +-0.2 %, inside the 0.6-1.0 % spread of the two off boots |
| boot to boot: off twice, on 256 twice, acceptance-sample off twice | identical texts and accept sequences every time (20 + 20 + 16 requests): any cycle-count difference between arms is the arm |
| keys the kernel reads, eager, graphs off, `SGLANG_MTP_DRAFT_TOPK_DEBUG=1` (`dbg-eager`, 137,100-token prompt) | 16 / 16 checks (8 a rank, cycles 1-6, 25, 50): the effective index buffer handed to the decode kernel == the independent reference exactly (representatives recomputed from K, the eager 069 formula, top 254 + first + last page, + tail); whole pages only, 256 distinct pages, tail exact, incremental representatives == from scratch |
| the same with `RESELECT=5` (`dbg-eager-r5`; the buffer then holds step 4's selection) | 16 / 16 |
| the same after a **graph replay** (`dbg-graph`, 131,724 tokens: the buffers the recorded kernel read) | 18 / 18 |
| unit test on serving-shape tensors (`unit_bench_select.py`, 25 checks) | all pass: dense flag bitwise equal to the plain dense call on 5 steps x 8 configurations; kernel output == fp64 softmax over exactly the selected keys (rel-L2 1.6e-3, the kernel's own e5m2 / bf16 level); 60 eager cycles growing across 3 page boundaries match the reference |

All 50 served checks matched exactly. The smallest gap between the k-th and (k+1)-th reference score was under
0.00005 on scores near 59 (one check; 0.0004 in the next closest). The reference and the Triton scorer sum in a
different order, so an exact tie could legitimately swap one page; the check line reports that as
`pages differing from the reference`, and it stayed 0.

## Quality gate (greedy text, only the draft changes)

| arm | 8 short prompts (80-319 tokens) | 8 mid prompts (8,993-9,968 tokens) | bench prompts 1K / 32K | 131K / 258K |
|---|---|---|---|---|
| on, 256 / 64 / 512 pages, RESELECT=5 (defaults: dense below 65,536 keys) | 8 / 8 identical | 8 / 8 identical | identical, same cycles | **differ** (after 699-793 of 1350 and 883 of 1529 chars) |
| on, 64 pages, MIN_KEYS=0 (selection active from 4,224 keys) | 8 / 8 identical | **5 / 8 identical** | identical (32K: on another path, 71 cycles against 70) | |
| acceptance sample at depth, 256 / 64 / 512 pages | | | | 2, 2, 2 of 16 identical |

**The literal gate passes** (short context, switch on: identical, because the read is dense there). **With
selection active the text changes on most requests, and that is path sensitivity, not a leak:**

- In all 55 requests whose text differs (13 here, counting both 256-page boots; 42 in the acceptance sample) the
  per-cycle accept sequence
  splits first and the text splits later, by a median of 50-117 tokens (`path_divergence.py`,
  `tables-path.md`, `tables-path-accept.md`). No request has different text on an unchanged path; 11 requests
  took a different path and still produced the same text.
- The target has no route to the change: only the draft backend object is armed (`_mtp_tk` is `None` on the
  target's), the frozen draft writes no KV, and its only output is the draft tokens.
- Control with no code of mine involved: the same server with `SPEC_DECODE=0` (plain greedy decode) against
  MTP-off gives **0 / 8 identical mid prompts**, 6 / 8 short, and a different 1K bench text. On this preset the
  text already depends on which tokens were verified together: the verify kernel reads the tokens of its own
  batch in bf16 (`k_ext` / `v_ext`) and committed ones from the e5m2 pool.

So a draft change cannot be gated on text identity at depth on this preset; it needs the task-level gates.

## Kernel level (one GPU, serving shapes, `unit_bench_select.py`)

5 full-layer reads of one draft cycle, CUDA-graph replay, us (median of 7 x 300):

| keys | arm | keys read | dense | top-pages | saved a cycle |
|---|---|---|---|---|---|
| 240,763 | 256 pages | 16,443 | 3742 | 548 | 3195 |
| 240,763 | 64 pages | 4,155 | 3756 | 281 | 3475 |
| 240,763 | 512 pages | 32,827 | 3774 | 807 | 2967 |
| 240,763 | 256 pages, RESELECT=5 | 16,443 | 3789 | 1037 | 2752 |
| 131,072 | 256 pages | 16,384 | 2135 | 513 | 1623 |
| 131,072 | 64 pages | 4,096 | 2136 | 269 | 1867 |
| 131,072 | 512 pages | 32,768 | 2132 | 766 | 1366 |
| 131,072 | 256 pages, RESELECT=5 | 16,384 | 2135 | 1002 | 1133 |

One selection, cumulative us (`select_breakdown.py`): GQA mean 5, + score kernel 27, + `topk` 72, + `sort` 102,
+ expand / gather / `where` / writes 124 (256 pages; 91 at 64 pages). This is also the whole cost of the dense
path while the switch is on.

## Not verified

- **Task quality at depth.** No needle, 256K reasoning probe, tool-use ladder, MMLU or agentic cell ran on the
  on arm. Text identity cannot stand in for them here (above).
- **Acceptance below ~4 %.** 8 questions per depth on one passage of one corpus; 64 pages' -5 % at 250K is
  about one sigma. `RESELECT=5` acceptance rests on the single bench prompt per depth.
- **"Byte-for-byte" when off** is shown behaviourally (identical texts and accept sequences against the
  pristine tree, timing inside boot spread) and by reading the diff (with the variable unset the added code is
  two attribute tests in `forward_decode` and one boolean test per hook in the worker); kernel launches were
  not traced and compared.
- **Batch size other than 1.** The preset captures only the batch-1 graph. Larger batches are meant to stay on
  the dense read (the selection is recorded only when `q.shape[0] == 1`; an eager batch sets the host dense
  flag) but no multi-request server was booted. DCP, MLA, paged KV and a draft `topk > 1` are refused at init
  with a warning, also not exercised.
- **Graph-mode key check with `RESELECT=5`.** Checked eagerly and in the unit test, not after a graph replay.
- **`MIN_KEYS` crossover.** Only 65,536 (default) and the forced extremes ran; 64 pages at 32K read -1.9 % cycle
  on one prompt, 256 pages between 16K and 65K was not measured.
- **Stale representatives across requests** are prevented by the prefill hook (32 rebuild lines for 16 requests
  x 2 ranks in each acceptance arm, as intended), not by a slot comparison; a flow that changes the committed
  prefix without a prefill batch would not be caught. None is known for this worker.
- The 4 tracebacks in every server log are the boot-time `_freeze_gc_after_server_warmup` connection error,
  present on the pristine tree too.

## Files

- `README.md`, `draft-toppages.diff` (unified diff against the backups, `patch -p1` from the tree root).
- **Backed-up files** (pre-edit copies, kept): `tree-backups/python/sglang/srt/layers/attention/triton_backend.py`
  (sha256 `5764f7fe...`), `tree-backups/python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py`
  (`c7797204...`). To revert: copy both over the tree files, or `patch -R -p1 < draft-toppages.diff`.
- `chain.log` (raw log of all 20 boots), `chain.sh` / `chain2.sh` / `chain3.sh` (arms), `runs/`:
  `<arm>-bench.json` + `.log` (bench_long_context), `<arm>-texts.json` (its completions, via `bench_capture.py`),
  `<arm>-parity-{short,mid}.json` (`parity_probe.py`), `acc-*-accept.json` (`accept_probe.py`),
  `<arm>-toppages-lines.log` (the server's `[mtp-draft-toppages]` / debug lines), `cycles.json` and
  `accept-cycles.json` (per-cycle accept lengths of every request, from the server logs).
- `make_tables.py`, `accept_tables.py`, `path_divergence.py`, `path_divergence_accept.py` and their outputs
  `tables-*.md`; `unit_bench_select.py` + `unit-bench.json`; `select_breakdown.py` + `select-breakdown.json`;
  `short-prompts.json`.
- Server logs stayed out of the repo: `/var/tmp/mtp-toppages-1202/<arm>-server.log` (11 MB in all).

To try it: `SGLANG_MTP_DRAFT_TOPK_PAGES=256 scripts/launch.sh gemma4-31b`; the boot log prints
`[mtp-draft-toppages] ON: ...` on both ranks and one `selection active` line per request past 65,536 keys.
