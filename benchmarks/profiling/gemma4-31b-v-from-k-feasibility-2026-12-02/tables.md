### k_norm weight, 384 unrotated dims

| layer | min abs w | max abs w | below 0.05 | below 0.01 | negative | = 2^-4 x | \|n\| at which K leaves the e5m2 normal range |
|---|---|---|---|---|---|---|---|
| 5 | 0.061523 | 0.061523 | 0 | 0 | 0 | 0.9844 | 9.92e-04 |
| 11 | 0.060303 | 0.060303 | 0 | 0 | 0 | 0.9648 | 1.01e-03 |
| 17 | 0.060547 | 0.060547 | 0 | 0 | 0 | 0.9688 | 1.01e-03 |
| 23 | 0.064453 | 0.064453 | 0 | 0 | 0 | 1.0312 | 9.47e-04 |
| 29 | 0.062500 | 0.062500 | 0 | 0 | 0 | 1.0000 | 9.77e-04 |
| 35 | 0.065430 | 0.065430 | 0 | 0 | 0 | 1.0469 | 9.33e-04 |
| 41 | 0.064941 | 0.064941 | 0 | 0 | 0 | 1.0391 | 9.40e-04 |
| 47 | 0.063477 | 0.063477 | 0 | 0 | 0 | 1.0156 | 9.62e-04 |
| 53 | 0.062988 | 0.062988 | 0 | 0 | 0 | 1.0078 | 9.69e-04 |
| 59 | 0.060059 | 0.060059 | 0 | 0 | 0 | 0.9609 | 1.02e-03 |

### verify kernel, 240,763 keys (stage 1 alone / full call, us; vs the shipped tree kernel)

| tile | variant | output | stage 1 | min-max | vs shipped | full call | rel-L2 vs fp64 (stock V / derived V) |
|---|---|---|---|---|---|---|---|
| 8x64x8 | tree kernel (shipped) | valid | 1207 | 1200-1224 | +0.0 % | 1229 (+0.0 %) | 1.7e-03 / 1.7e-02 |
| 8x64x8 | copy of stock | valid | 1218 | 1211-1229 | +0.9 % | 1241 (+1.0 %) | 1.7e-03 / 1.7e-02 |
| 8x64x8 | no V load, P.K^T (upper bound, wrong output) | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid where: masked 128-dim V load + K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 139264, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | no P.V at all (QK + softmax only, wrong output) | wrong (timing only) | 634 | 618-640 | -47.5 % | 661 (-46.2 %) | 1.0e+00 / 1.0e+00 |
| 8x64x8 | 128-dim V gather + 128-wide dot only (wrong output) | wrong (timing only) | 854 | 848-863 | -29.2 % | 874 (-28.8 %) | 9.9e-01 / 9.9e-01 |
| 8x64x8 | stock with V reads confined to 64 hot rows (no V traffic, wrong output) | wrong (timing only) | 1142 | 1132-1153 | -5.4 % | 1162 (-5.4 %) | 1.7e+00 / 1.7e+00 |
| 8x64x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 1129 | 1116-1139 | -6.4 % | 1149 (-6.5 %) | 9.4e-01 / 9.4e-01 |
| 8x64x8 | hybrid re-read: 128 dims from V, 384 from the K rows, x 1/w | valid | 2483 | 2467-2493 | +105.8 % | 2513 (+104.5 %) | 1.7e-02 / 1.7e-03 |
| 8x64x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 139264, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid transposed: acc^T += K . P^T, [N,128] V gather + 128-wide dot, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | tree kernel | valid | 1601 | 1590-1616 | +32.7 % | 1624 (+32.2 %) | 1.7e-03 / 1.7e-02 |
| 8x32x8 | copy of stock | valid | 1607 | 1596-1622 | +33.2 % | 1621 (+32.0 %) | 1.7e-03 / 1.7e-02 |
| 8x32x8 | no V load, P.K^T (upper bound, wrong output) | wrong (timing only) | 1416 | 1413-1432 | +17.4 % | 1441 (+17.3 %) | 9.4e-01 / 9.4e-01 |
| 8x32x8 | hybrid where: masked 128-dim V load + K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | valid | 1778 | 1775-1794 | +47.3 % | 1807 (+47.1 %) | 1.7e-02 / 1.7e-03 |
| 8x32x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 1542 | 1537-1555 | +27.8 % | 1562 (+27.1 %) | 9.4e-01 / 9.4e-01 |
| 8x32x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | wrong (timing only) | 1640 | 1631-1656 | +35.9 % | 1659 (+35.1 %) | 9.4e-01 / 9.4e-01 |
| 8x32x8 | hybrid transposed: acc^T += K . P^T, [N,128] V gather + 128-wide dot, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 4x32x4 | tree kernel | valid | 1446 | 1439-1464 | +19.8 % | 1471 (+19.7 %) | 1.7e-03 / 1.7e-02 |
| 4x32x4 | copy of stock | valid | 1420 | 1411-1435 | +17.7 % | 1450 (+18.0 %) | 1.7e-03 / 1.7e-02 |
| 4x32x4 | no V load, P.K^T (upper bound, wrong output) | wrong (timing only) | 1705 | 1697-1711 | +41.3 % | 1730 (+40.8 %) | 9.4e-01 / 9.4e-01 |
| 4x32x4 | hybrid where: masked 128-dim V load + K^T, x 1/w | valid | 2224 | 2217-2236 | +84.3 % | 2249 (+83.1 %) | 1.7e-02 / 1.7e-03 |
| 4x32x4 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | valid | 2389 | 2379-2403 | +98.0 % | 2414 (+96.5 %) | 1.7e-02 / 1.7e-03 |
| 4x32x4 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | valid | 2079 | 2073-2095 | +72.3 % | 2104 (+71.3 %) | 1.7e-02 / 1.7e-03 |
| 4x32x4 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | wrong (timing only) | 2462 | 2453-2477 | +104.1 % | 2495 (+103.1 %) | 9.4e-01 / 9.4e-01 |
| 4x64x8 | tree kernel | valid | 1552 | 1543-1559 | +28.6 % | 1576 (+28.3 %) | 1.7e-03 / 1.7e-02 |
| 4x64x8 | copy of stock | valid | 1546 | 1540-1559 | +28.1 % | 1573 (+28.0 %) | 1.7e-03 / 1.7e-02 |
| 4x64x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 1488 | 1485-1498 | +23.3 % | 1512 (+23.0 %) | 9.4e-01 / 9.4e-01 |
| 4x64x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |

### verify kernel, 32,731 keys (stage 1 alone / full call, us; vs the shipped tree kernel)

| tile | variant | output | stage 1 | min-max | vs shipped | full call | rel-L2 vs fp64 (stock V / derived V) |
|---|---|---|---|---|---|---|---|
| 8x64x8 | tree kernel (shipped) | valid | 178 | 175-179 | +0.0 % | 201 (+0.0 %) | 1.9e-03 / 3.9e-02 |
| 8x64x8 | copy of stock | valid | 179 | 177-180 | +0.3 % | 203 (+1.3 %) | 1.9e-03 / 3.9e-02 |
| 8x64x8 | no V load, P.K^T (upper bound, wrong output) | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid where: masked 128-dim V load + K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 139264, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | no P.V at all (QK + softmax only, wrong output) | wrong (timing only) | 95 | 94-96 | -46.5 % | 121 (-39.6 %) | 1.0e+00 / 1.0e+00 |
| 8x64x8 | 128-dim V gather + 128-wide dot only (wrong output) | wrong (timing only) | 126 | 126-128 | -29.0 % | 151 (-24.6 %) | 9.5e-01 / 9.6e-01 |
| 8x64x8 | stock with V reads confined to 64 hot rows (no V traffic, wrong output) | wrong (timing only) | 169 | 167-170 | -5.2 % | 194 (-3.5 %) | 1.6e+00 / 1.6e+00 |
| 8x64x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 166 | 166-169 | -6.5 % | 191 (-5.1 %) | 9.5e-01 / 9.5e-01 |
| 8x64x8 | hybrid re-read: 128 dims from V, 384 from the K rows, x 1/w | valid | 351 | 351-352 | +97.3 % | 380 (+89.3 %) | 3.9e-02 / 2.0e-03 |
| 8x64x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 139264, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x64x8 | hybrid transposed: acc^T += K . P^T, [N,128] V gather + 128-wide dot, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | tree kernel | valid | 230 | 228-230 | +29.0 % | 250 (+24.7 %) | 1.9e-03 / 3.9e-02 |
| 8x32x8 | copy of stock | valid | 228 | 227-228 | +27.8 % | 252 (+25.7 %) | 1.9e-03 / 3.9e-02 |
| 8x32x8 | no V load, P.K^T (upper bound, wrong output) | wrong (timing only) | 201 | 201-202 | +13.1 % | 227 (+13.0 %) | 9.5e-01 / 9.5e-01 |
| 8x32x8 | hybrid where: masked 128-dim V load + K^T, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | valid | 259 | 257-260 | +45.5 % | 280 (+39.5 %) | 3.9e-02 / 2.0e-03 |
| 8x32x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 219 | 219-221 | +23.2 % | 245 (+21.9 %) | 9.5e-01 / 9.5e-01 |
| 8x32x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |
| 8x32x8 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | wrong (timing only) | 232 | 232-233 | +30.2 % | 258 (+28.4 %) | 9.5e-01 / 9.5e-01 |
| 8x32x8 | hybrid transposed: acc^T += K . P^T, [N,128] V gather + 128-wide dot, x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 101376. Reduc | | | | |
| 4x32x4 | tree kernel | valid | 206 | 205-206 | +15.5 % | 228 (+13.8 %) | 1.9e-03 / 3.9e-02 |
| 4x32x4 | copy of stock | valid | 200 | 199-202 | +12.2 % | 224 (+11.7 %) | 1.9e-03 / 3.9e-02 |
| 4x32x4 | no V load, P.K^T (upper bound, wrong output) | wrong (timing only) | 243 | 242-244 | +36.5 % | 270 (+34.6 %) | 9.5e-01 / 9.5e-01 |
| 4x32x4 | hybrid where: masked 128-dim V load + K^T, x 1/w | valid | 317 | 315-318 | +77.8 % | 343 (+70.9 %) | 3.9e-02 / 2.0e-03 |
| 4x32x4 | hybrid split: [N,128] V gather + 128-wide dot, P.K^T, x 1/w | valid | 342 | 340-343 | +91.9 % | 367 (+82.6 %) | 3.9e-02 / 2.0e-03 |
| 4x32x4 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | valid | 299 | 298-300 | +68.0 % | 322 (+60.5 %) | 3.9e-02 / 2.0e-03 |
| 4x32x4 | no V load, transposed accumulate acc^T += K . P^T (upper bound, wrong output) | wrong (timing only) | 347 | 347-349 | +95.0 % | 374 (+86.2 %) | 9.5e-01 / 9.5e-01 |
| 4x64x8 | tree kernel | valid | 221 | 220-222 | +24.3 % | 246 (+22.6 %) | 1.9e-03 / 3.9e-02 |
| 4x64x8 | copy of stock | valid | 221 | 220-223 | +24.3 % | 247 (+22.9 %) | 1.9e-03 / 3.9e-02 |
| 4x64x8 | no V read: V operand = second (cached) K load (upper bound, wrong output) | wrong (timing only) | 213 | 212-213 | +19.5 % | 238 (+18.4 %) | 9.5e-01 / 9.5e-01 |
| 4x64x8 | hybrid two loads: masked 128-dim V load + full cached K re-read, where(), x 1/w | - | does not compile: OutOfResources: out of resource: shared memory, Required: 102400, Hardware limit: 101376. Reduc | | | | |

### draft / plain-decode kernel, 240,763 keys

| splits | variant | stage 1 | min-max | full call | saving, stage 1 |
|---|---|---|---|---|---|
| 64 | stock | 743 | 731-754 | 756 |  |
| 64 | no V load, v = trans(k) (HAS_MLA path; wrong output) | 624 | 618-636 | 652 | -120 us (-16.1 %) |
| 40 | stock | 660 | 655-663 | 668 |  |
| 40 | no V load, v = trans(k) (HAS_MLA path; wrong output) | 536 | 534-539 | 549 | -124 us (-18.7 %) |

### draft / plain-decode kernel, 32,731 keys

| splits | variant | stage 1 | min-max | full call | saving, stage 1 |
|---|---|---|---|---|---|
| 64 | stock | 115 | 114-117 | 133 |  |
| 64 | no V load, v = trans(k) (HAS_MLA path; wrong output) | 91 | 91-91 | 111 | -24 us (-20.5 %) |
| 40 | stock | 100 | 99-103 | 109 |  |
| 40 | no V load, v = trans(k) (HAS_MLA path; wrong output) | 79 | 78-79 | 89 | -22 us (-21.8 %) |

### captured K / V: server-side checks

| layer | rank | rows | c | pool K / V bytes == torch e5m2 cast | unrotated: K == bf16(c V) | unrotated: max rel dev of K from c V | rotated: K == bf16(c V) |
|---|---|---|---|---|---|---|---|
| 5 | 0 | 63,149 | 0.061523 | 1.0000 / 1.0000 | 74.30 % | 7.1e+00 | 0.42 % |
| 5 | 1 | 63,149 | 0.061523 | 1.0000 / 1.0000 | 74.30 % | 5.9e-01 | 0.43 % |
| 29 | 0 | 63,149 | 0.062500 | 1.0000 / 1.0000 | 99.97 % | 6.3e+00 | 0.45 % |
| 29 | 1 | 63,149 | 0.062500 | 1.0000 / 1.0000 | 99.96 % | 1.1e+00 | 0.45 % |
| 59 | 0 | 63,149 | 0.060059 | 1.0000 / 1.0000 | 73.62 % | 1.4e+00 | 0.43 % |
| 59 | 1 | 63,149 | 0.060059 | 1.0000 / 1.0000 | 73.65 % | 9.3e-01 | 0.42 % |

### elementwise, 384 unrotated dims (error against the bf16 V)

| layer | rank | stock e5m2 V: rel err rms / max | derived K/c: rel err rms / max | abs err rms / V rms: stock | derived | derived - stock | derived == stock exactly | K subnormal or 0 | K = 0 where V != 0 | error correlation |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 0 | 0.0528 / 1.00 | 0.0540 / 1.03 | 0.0527 | 0.0527 | 0.0506 | 0.00 % | 0.074 % | 0.0091 % | 0.539 |
| 5 | 1 | 0.0528 / 1.00 | 0.0539 / 1.00 | 0.0528 | 0.0529 | 0.0507 | 0.00 % | 0.072 % | 0.0087 % | 0.541 |
| 29 | 0 | 0.0528 / 1.00 | 0.0537 / 1.00 | 0.0526 | 0.0526 | 0.0000 | 99.94 % | 0.080 % | 0.0062 % | 1.000 |
| 29 | 1 | 0.0528 / 1.00 | 0.0536 / 1.00 | 0.0527 | 0.0527 | 0.0000 | 99.95 % | 0.078 % | 0.0050 % | 1.000 |
| 59 | 0 | 0.0528 / 1.00 | 0.0538 / 1.00 | 0.0527 | 0.0529 | 0.0744 | 0.00 % | 0.081 % | 0.0062 % | 0.004 |
| 59 | 1 | 0.0528 / 1.00 | 0.0537 / 1.00 | 0.0527 | 0.0526 | 0.0742 | 0.00 % | 0.074 % | 0.0060 % | 0.010 |

### attention output o = sum p V, real queries (rel-L2 per query row x head: median / p90 / p99 / max)

| layer | rank | samples | context | n_eff median | stock vs bf16 V | derived vs bf16 V | derived vs stock | derived err / stock err (median, p90) | derived closer |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 0 | 32,768 | 3,969-63,149 | 286.4 | 0.0072 / 0.0374 / 0.0598 / 0.0632 | 0.0071 / 0.0343 / 0.0506 / 0.0562 | 0.0051 / 0.0159 / 0.0537 / 0.0767 | 0.986, 1.141 | 58.1 % |
| 5 | 1 | 32,768 | 3,969-63,149 | 75.7 | 0.0133 / 0.0391 / 0.0499 / 0.0594 | 0.0136 / 0.0413 / 0.0513 / 0.0663 | 0.0099 / 0.0294 / 0.0705 / 0.1088 | 1.015, 1.108 | 37.7 % |
| 29 | 0 | 32,768 | 3,969-63,149 | 116.1 | 0.0122 / 0.0245 / 0.0407 / 0.0797 | 0.0122 / 0.0245 / 0.0407 / 0.0797 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 1.000, 1.000 | 51.1 % |
| 29 | 1 | 32,768 | 3,969-63,149 | 185.7 | 0.0182 / 0.0465 / 0.0921 / 0.1533 | 0.0182 / 0.0465 / 0.0921 / 0.1533 | 0.0000 / 0.0000 / 0.0000 / 0.0001 | 1.000, 1.000 | 61.1 % |
| 59 | 0 | 32,768 | 3,969-63,149 | 55.6 | 0.0141 / 0.0433 / 0.0622 / 0.0870 | 0.0160 / 0.0548 / 0.0673 / 0.0929 | 0.0202 / 0.0874 / 0.1174 / 0.1436 | 1.074, 1.677 | 32.9 % |
| 59 | 1 | 32,768 | 3,969-63,149 | 73.7 | 0.0145 / 0.0656 / 0.0818 / 0.1020 | 0.0112 / 0.0404 / 0.0516 / 0.0765 | 0.0159 / 0.0489 / 0.0670 / 0.1100 | 0.959, 1.160 | 61.5 % |

### rebuilt from the checkpoint weights

| layer | hidden states | rows | abs err rms / V rms: stock | derived | derived - stock | derived == stock exactly | rebuilt V vs server V (cos mean / rel-L2) |
|---|---|---|---|---|---|---|---|
| 29 | random | 4096 | 0.0529 | 0.0529 | 0.0000 | 99.95 % | |
| 29 | real (pid 3516882) | 512 | 0.0533 | 0.0533 | 0.0000 | 99.94 % | 0.99916 / 0.0409 (KV heads [0, 1]) |
| 29 | real (pid 3516883) | 512 | 0.0533 | 0.0533 | 0.0000 | 99.94 % | 0.99891 / 0.0467 (KV heads [2, 3]) |
| 59 | random | 4096 | 0.0529 | 0.0529 | 0.0744 | 0.00 % | |
| 59 | real (pid 3516882) | 512 | 0.0528 | 0.0527 | 0.0744 | 0.00 % | 0.99891 / 0.0466 (KV heads [0, 1]) |
| 59 | real (pid 3516883) | 512 | 0.0528 | 0.0527 | 0.0744 | 0.00 % | 0.99894 / 0.0460 (KV heads [2, 3]) |

