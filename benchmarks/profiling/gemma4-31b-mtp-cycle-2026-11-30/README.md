# gemma4-31b: where an MTP draft cycle goes (2026-11-30)

GPU profile of 12 cycles on the shipped preset (fp8 e5m2 KV, Google's MTP assistant draft), rank 0, at a 1K and a
250K prefix (`cycle-1000.txt`, `cycle-250000.txt`; `scripts`: the Inkling profiler with this tokenizer).

| | 1K | 250K |
|---|---|---|
| cycle | 20.4 ms | 36.7 ms |
| Marlin INT4 GEMMs (241 a cycle) | 10.9 ms | 10.8 ms |
| target verify attention, `_verify_mla_prefix_stage1` (60 visits) | 1.1 ms | 12.5 ms (208 us a visit) |
| draft attention over the target KV, `_fwd_grouped_kernel_stage1` (20 visits) | 0.4 ms | 4.2 ms (210 us a visit) |
| tied-head GEMV (5) | 1.5 ms | 1.6 ms |

The depth cost is 16.3 ms of KV reads: 80 visits a cycle, about 205 us each. The weight GEMMs are flat. An int32 slot
table for the verify kernel is a null (`../gemma4-31b-verify-int32-tables-2026-11-30/`). What is left at depth is the
number of KV reads a cycle (the draft re-reads the target KV on each of its steps) and the bytes per read.
