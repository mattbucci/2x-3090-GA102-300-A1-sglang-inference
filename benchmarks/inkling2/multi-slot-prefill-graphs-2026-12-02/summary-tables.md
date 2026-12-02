## boot
| arm | prefill graph capture | graph memory (GB a rank) | KV pool (tokens) | GPU memory left after boot (GB) | request slots |
|---|---|---|---|---|---|
| one-slot-off | none | - | 546,858 | 4.99 | 1 |
| one-slot | 3.6 s | 0.30 | 546,858 | 4.78 | 1 |
| team32-off | none | - | 369,218 | 2.12 | 31 |
| team32-bs1 | 3.8 s | 0.48 | 369,218 | 1.92 | 31 |
| team32-multi8 | 3.7 s | 0.49 | 369,218 | 1.9 | 31 |

## follow-up first token, one request at a time (measure_extend_cost.py, median of 5, ms)
| prefix | suffix asked | new tokens served | one-slot-off | one-slot | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|---|---|---|
| 10,000 | +1 | 36 | 107 | 43 | 109 | 43 | 41 |
| 10,000 | +64 | 96 | 106 | 62 | 106 | 62 | 61 |
| 10,000 | +256 | 246 | 108 | 84 | 108 | 85 | 84 |
| 32,768 | +1 | 5 | 110 | 29 | 110 | 29 | 27 |
| 32,768 | +64 | 65 | 109 | 68 | 110 | 68 | 66 |
| 32,768 | +256 | 215 | 113 | 99 | 112 | 99 | 97 |
| 131,072 | +1 | 2 | 124 | 39 | 126 | 42 | 40 |
| 131,072 | +64 | 61 | 127 | 78 | 125 | 79 | 79 |
| 131,072 | +256 | 212 | 172 | 163 | 170 | 164 | 160 |

## follow-ups released together (TTFT ms, p50 / p90 / max over 5 rounds)
| at once | suffix asked | new tokens each | one-slot-off | one-slot | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|---|---|---|
| 4 | +1 | 44..45 | - | - | 212 / 218 / 219 | 145 / 149 / 149 | 119 / 130 / 132 |
| 4 | +64 | 104..107 | - | - | 213 / 214 / 215 | 170 / 170 / 171 | 166 / 168 / 169 |
| 16 | +1 | 44..45 | - | - | 297 / 322 / 330 | 286 / 312 / 318 | 233 / 268 / 273 |
| 16 | +64 | 106..107 | - | - | 451 / 466 / 473 | 406 / 496 / 502 | 450 / 498 / 502 |

## follow-ups while 15 other requests decode (TTFT ms, p50 / p90 / max over 10 rounds)
| at once | suffix asked | new tokens each | one-slot-off | one-slot | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|---|---|---|
| 1 | +1 | 44..45 | - | - | 210 / 213 / 216 | 153 / 154 / 154 | 150 / 151 / 156 |
| 1 | +64 | 104..107 | - | - | 218 / 221 / 222 | 127 / 178 / 179 | 126 / 128 / 178 |
| 4 | +1 | 44..45 | - | - | 222 / 231 / 236 | 225 / 227 / 228 | 202 / 203 / 246 |
| 4 | +64 | 104..107 | - | - | 246 / 248 / 249 | 249 / 253 / 254 | 251 / 253 / 254 |

## fan-out shape (total output tok/s)
| test | n | one-slot-off | one-slot | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|---|---|
| conc.py (short prompts) | 16 | - | - | 679.0 | 662.3 | 674.1 |
| conc.py (short prompts) | 24 | - | - | 1098.2 | 1100.8 | 1099.4 |
| conc.py (short prompts) | 31 | - | - | 1254.3 | 1239.6 | 1251.1 |
| conc_ctx.py 8000 | 16 | - | - | 779.8 (ctx 10833, cached 1.00) | 759.6 (ctx 10833, cached 1.00) | 787.9 (ctx 10833, cached 1.00) |
| conc_ctx.py 8000 | 24 | - | - | 889.7 (ctx 10998, cached 1.00) | 867.7 (ctx 10998, cached 1.00) | 883.3 (ctx 10998, cached 1.00) |
| conc_ctx.py 8000 | 31 | - | - | 200.1 (ctx 11949, cached 0.46) | 325.0 (ctx 11949, cached 0.73) | 170.1 (ctx 11949, cached 0.34) |

## prefill batches by phase: batches / through a graph / of those multi-request / batches of <=256 tokens
| phase | one-slot-off | one-slot | team32-off | team32-bs1 | team32-multi8 |
|---|---|---|---|---|---|
| greedy | 188 / 0 / 0 / 188 | 184 / 184 / 0 / 184 | 118 / 0 / 0 / 107 | 117 / 102 / 0 / 105 | 119 / 108 / 4 / 108 |
| rows | 191 / 0 / 0 / 191 | 186 / 186 / 0 / 186 | 80 / 0 / 0 / 78 | 76 / 67 / 0 / 73 | 140 / 137 / 6 / 137 |
| caps | 9 / 0 / 0 / 9 | 18 / 18 / 0 / 18 | 4 / 0 / 0 / 4 | 12 / 7 / 0 / 11 | 12 / 11 / 4 / 11 |
| turns | 90 / 0 / 0 / 46 | 88 / 44 / 0 / 44 | 92 / 0 / 0 / 48 | 92 / 48 / 0 / 48 | 92 / 48 / 0 / 48 |
| followups-sync | - | - | 92 / 0 / 0 / 29 | 97 / 24 / 0 / 30 | 98 / 33 / 8 / 33 |
| followups-bg15 | - | - | 55 / 0 / 0 / 32 | 59 / 25 / 0 / 36 | 61 / 40 / 16 / 40 |
| fanout-conc | - | - | 7 / 0 / 0 / 5 | 9 / 3 / 0 / 5 | 10 / 7 / 4 / 7 |
| fanout-conc-ctx | - | - | 149 / 0 / 0 / 4 | 128 / 5 / 0 / 8 | 163 / 8 / 5 / 8 |
| rows2 | - | - | - | 136 / 132 / 0 / 135 | - |

## log scan
- one-slot-off: tracebacks 0, error lines 0, fallback/unguided lines 0 ()
- one-slot: tracebacks 0, error lines 0, fallback/unguided lines 2 (FABRIC handle export failed on rank N; falling back to POSIX)
- team32-off: tracebacks 0, error lines 0, fallback/unguided lines 4 (FABRIC handle export failed on rank N; falling back to POSIX)
- team32-bs1: tracebacks 0, error lines 0, fallback/unguided lines 6 (Capturing prefill shape (num_tokens=N avail_mem=N.N GB):  N%; FABRIC handle export failed on rank N; falling back to POSIX; Capturing batches (bs=N avail_mem=N.N GB): N%|██████████| N/)
- team32-multi8: tracebacks 0, error lines 0, fallback/unguided lines 6 (FABRIC handle export failed on rank N; falling back to POSIX)

# exploratory: graph buckets to 1024 (one request slot)
## boot
| arm | prefill graph capture | graph memory (GB a rank) | KV pool (tokens) | GPU memory left after boot (GB) | request slots |
|---|---|---|---|---|---|
| team32-off.big | none | - | 369,218 | 2.12 | 31 |
| team32-bs1.b1024 | 4.5 s | 0.70 | 369,218 | 1.83 | 31 |

## follow-up first token, one request at a time (measure_extend_cost.py, median of 5, ms)
| prefix | suffix asked | new tokens served | team32-off.big | team32-bs1.b1024 |
|---|---|---|---|---|

## follow-ups released together (TTFT ms, p50 / p90 / max over 5 rounds)
| at once | suffix asked | new tokens each | team32-off.big | team32-bs1.b1024 |
|---|---|---|---|---|

## follow-ups while 15 other requests decode (TTFT ms, p50 / p90 / max over 10 rounds)
| at once | suffix asked | new tokens each | team32-off.big | team32-bs1.b1024 |
|---|---|---|---|---|

## fan-out shape (total output tok/s)
| test | n | team32-off.big | team32-bs1.b1024 |
|---|---|---|---|
| conc.py (short prompts) | 16 | 691.3 | 684.1 |
| conc.py (short prompts) | 24 | 1099.1 | 1098.2 |
| conc.py (short prompts) | 31 | 1247.3 | 1245.4 |
| conc_ctx.py 8000 | 16 | 776.4 (ctx 10833, cached 1.00) | 718.9 (ctx 10833, cached 0.98) |
| conc_ctx.py 8000 | 24 | 879.4 (ctx 10998, cached 1.00) | 843.2 (ctx 10998, cached 0.99) |

## prefill batches by phase: batches / through a graph / of those multi-request / batches of <=256 tokens
| phase | team32-off.big | team32-bs1.b1024 |
|---|---|---|
| rows | 144 / 0 / 0 / 142 | 144 / 135 / 0 / 142 |
| bigturns | 41 / 0 / 0 / 12 | 41 / 32 / 0 / 12 |
| followups-bg15 | 25 / 0 / 0 / 1 | 25 / 20 / 0 / 1 |
| fanout-conc | 7 / 0 / 0 / 3 | 9 / 3 / 0 / 5 |
| fanout-conc-ctx | 71 / 0 / 0 / 3 | 71 / 1 / 0 / 0 |

## log scan
- team32-off.big: tracebacks 0, error lines 0, fallback/unguided lines 4 (FABRIC handle export failed on rank N; falling back to POSIX)
- team32-bs1.b1024: tracebacks 0, error lines 0, fallback/unguided lines 6 (FABRIC handle export failed on rank N; falling back to POSIX)
