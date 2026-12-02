### launch signature against the server capture

- verify/global/server-entry `_verify_mla_prefix_stage1` grid [1, 2, 40]: identical to the server's = True
- verify/global/server-entry `_verify_mla_combine_stage2` grid [1, 16]: identical to the server's = True
- verify/sliding/server-entry `_verify_mla_prefix_stage1` grid [1, 8, 40]: identical to the server's = True
- verify/sliding/server-entry `_verify_mla_combine_stage2` grid [1, 16]: identical to the server's = True
- copy kernel `_pv_stage1` (PV aside): identical to the server's = True; Q torch.bfloat16, K/V torch.float8_e5m2, UPCAST_K True

### tensor-core instructions per warp in the compiled stage-1 kernel (PTX)

| tile | kernel | mma.sync instructions | shared memory, B | instruction stream = tree kernel's |
|---|---|---|---|---|
| 8x64x8 | tree kernel | 256 x bf16 x bf16 -> f32 | 98304 |  |
| 8x64x8 | PV 0: copy of the tree kernel (control) | 256 x bf16 x bf16 -> f32 | 98304 | yes |
| 8x64x8 | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 256 x bf16 x bf16 -> f32 | 98304 | no |
| 8x64x8 | PV 2: fp32 P x fp32 V, tf32 dot | 128 x bf16 x bf16 -> f32, 256 x tf32 x tf32 -> f32 (k8) | 98304 | no |
| 8x64x8 | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 128 x bf16 x bf16 -> f32, 128 x f16 x f16 -> f32 | 98304 | no |
| 8x64x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 128 x bf16 x bf16 -> f32, 128 x f16 x f16 -> f32 | 98304 | no |
| 8x64x8 | PV 7: (e) bf16 operands, acc passed into tl.dot | 256 x bf16 x bf16 -> f32 | 98304 | no |
| 8x64x8 | PV 8: (e) fp16 operands, acc passed into tl.dot | 128 x bf16 x bf16 -> f32, 128 x f16 x f16 -> f32 | 98304 | no |
| 8x64x8 | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 128 x bf16 x bf16 -> f32, 128 x f16 x f16 -> f16 | 98304 | no |
| 8x64x8 | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 256 x bf16 x bf16 -> f32 | 98304 | no |
| 8x64x8 | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 128 x bf16 x bf16 -> f32, 128 x f16 x f16 -> f32 | 98304 | no |
| 8x64x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 256 x f16 x f16 -> f32 | 98304 | no |
| 8x64x8 | PV 11: no P.V at all (timing floor, wrong output) | 128 x bf16 x bf16 -> f32 | 98304 | no |
| 8x32x8 | tree kernel | 192 x bf16 x bf16 -> f32 | 81920 |  |
| 8x32x8 | PV 0: copy of the tree kernel (control) | 192 x bf16 x bf16 -> f32 | 81920 | yes |
| 8x32x8 | PV 2: fp32 P x fp32 V, tf32 dot | 128 x bf16 x bf16 -> f32, 128 x tf32 x tf32 -> f32 (k8) | 81920 | no |
| 8x32x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 128 x bf16 x bf16 -> f32, 64 x f16 x f16 -> f32 | 81920 | no |
| 8x32x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 192 x f16 x f16 -> f32 | 81920 | no |

### stage 1, 240,763 keys (us per call, median (min-max) of 10 repeats)

| tile | variant | stage 1 | vs this tile's tree kernel | vs shipped | stage 1 + stage 2 | vs tree |
|---|---|---|---|---|---|---|
| 8x64x8 | tree kernel (shipped) | 1205 (1159-1210) | +0.0 % | +0.0 % | 1227 (1219-1235) | +0.0 % |
| 8x64x8 | PV 0: copy of the tree kernel (control) | 1206 (1167-1212) | +0.1 % | +0.1 % | 1227 (1215-1232) | -0.0 % |
| 8x64x8 | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 1205 (1176-1211) | -0.0 % | -0.0 % | 1225 (1211-1233) | -0.2 % |
| 8x64x8 | PV 2: fp32 P x fp32 V, tf32 dot | 2373 (2353-2378) | +96.9 % | +96.9 % | 2401 (2379-2407) | +95.6 % |
| 8x64x8 | PV 3: fp32 P x fp32 V, ieee dot | does not build: OutOfResources: out of resource: shared memory, Required: 21 ... ource: shared memory, Required: 212992, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x64x8 | PV 4: (c) P.to(bf16) x V left in float8_e5m2 (mixed dot) | does not build: CompilationError: at 169:23: p = tl.exp(qk - n_e_max[:, None ... ), input_precision="ieee") elif PV == 4: acc += tl.dot(p.to(tl.bfloat16), v_raw) ^ Unsupported rhs dtype fp8e5 | | | | |
| 8x64x8 | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 1159 (1147-1167) | -3.9 % | -3.9 % | 1182 (1157-1188) | -3.7 % |
| 8x64x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1164 (1156-1171) | -3.5 % | -3.5 % | 1187 (1163-1192) | -3.3 % |
| 8x64x8 | PV 7: (e) bf16 operands, acc passed into tl.dot | 1201 (1195-1212) | -0.3 % | -0.3 % | 1227 (1203-1236) | -0.0 % |
| 8x64x8 | PV 8: (e) fp16 operands, acc passed into tl.dot | 1161 (1149-1171) | -3.7 % | -3.7 % | 1189 (1170-1196) | -3.1 % |
| 8x64x8 | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1886 (1877-1891) | +56.5 % | +56.5 % | 1915 (1906-1920) | +56.0 % |
| 8x64x8 | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 1206 (1195-1215) | +0.0 % | +0.0 % | 1222 (1205-1232) | -0.4 % |
| 8x64x8 | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 3277 (3274-3278) | +171.9 % | +171.9 % | 3307 (3304-3309) | +169.5 % |
| 8x64x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1116 (1107-1129) | -7.4 % | -7.4 % | 1140 (1123-1145) | -7.1 % |
| 8x64x8 | PV 11: no P.V at all (timing floor, wrong output) | 632 (620-637) | -47.6 % | -47.6 % | 656 (646-661) | -46.5 % |
| 8x64x8 | PV 14: bf16 dot on one V tile loaded before the loop (no V load / conversion; timing only, wrong output) | does not build: OutOfResources: out of resource: shared memory, Required: 16 ... ource: shared memory, Required: 163840, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x32x8 | tree kernel | 1602 (1585-1609) | +0.0 % | +32.9 % | 1629 (1605-1636) | +0.0 % |
| 8x32x8 | PV 0: copy of the tree kernel (control) | 1604 (1582-1615) | +0.1 % | +33.0 % | 1627 (1606-1634) | -0.1 % |
| 8x32x8 | PV 2: fp32 P x fp32 V, tf32 dot | 2192 (2176-2204) | +36.8 % | +81.8 % | 2212 (2195-2226) | +35.8 % |
| 8x32x8 | PV 3: fp32 P x fp32 V, ieee dot | does not build: OutOfResources: out of resource: shared memory, Required: 13 ... ource: shared memory, Required: 139264, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x32x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1547 (1524-1557) | -3.4 % | +28.3 % | 1571 (1547-1578) | -3.5 % |
| 8x32x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1428 (1402-1435) | -10.9 % | +18.5 % | 1447 (1429-1454) | -11.2 % |

### stage 1, 32,731 keys (us per call, median (min-max) of 10 repeats)

| tile | variant | stage 1 | vs this tile's tree kernel | vs shipped | stage 1 + stage 2 | vs tree |
|---|---|---|---|---|---|---|
| 8x64x8 | tree kernel (shipped) | 178 (175-179) | +0.0 % | +0.0 % | 200 (200-201) | +0.0 % |
| 8x64x8 | PV 0: copy of the tree kernel (control) | 177 (176-180) | -0.2 % | -0.2 % | 200 (200-202) | -0.0 % |
| 8x64x8 | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 177 (175-178) | -0.3 % | -0.3 % | 201 (200-202) | +0.4 % |
| 8x64x8 | PV 2: fp32 P x fp32 V, tf32 dot | 341 (340-342) | +91.9 % | +91.9 % | 367 (367-369) | +83.6 % |
| 8x64x8 | PV 3: fp32 P x fp32 V, ieee dot | does not build: OutOfResources: out of resource: shared memory, Required: 21 ... ource: shared memory, Required: 212992, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x64x8 | PV 4: (c) P.to(bf16) x V left in float8_e5m2 (mixed dot) | does not build: CompilationError: at 169:23: p = tl.exp(qk - n_e_max[:, None ... ), input_precision="ieee") elif PV == 4: acc += tl.dot(p.to(tl.bfloat16), v_raw) ^ Unsupported rhs dtype fp8e5 | | | | |
| 8x64x8 | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 171 (171-173) | -3.6 % | -3.6 % | 194 (194-196) | -2.9 % |
| 8x64x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 171 (171-173) | -3.5 % | -3.5 % | 194 (194-196) | -2.7 % |
| 8x64x8 | PV 7: (e) bf16 operands, acc passed into tl.dot | 178 (177-179) | +0.1 % | +0.1 % | 200 (199-201) | -0.2 % |
| 8x64x8 | PV 8: (e) fp16 operands, acc passed into tl.dot | 171 (171-173) | -3.6 % | -3.6 % | 195 (194-196) | -2.6 % |
| 8x64x8 | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 283 (283-284) | +59.5 % | +59.5 % | 310 (309-311) | +54.9 % |
| 8x64x8 | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 178 (176-179) | +0.1 % | +0.1 % | 200 (199-201) | -0.1 % |
| 8x64x8 | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 477 (476-477) | +168.2 % | +168.2 % | 505 (505-506) | +152.8 % |
| 8x64x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 166 (164-167) | -6.7 % | -6.7 % | 189 (188-190) | -5.6 % |
| 8x64x8 | PV 11: no P.V at all (timing floor, wrong output) | 96 (95-96) | -46.2 % | -46.2 % | 120 (119-120) | -40.1 % |
| 8x64x8 | PV 14: bf16 dot on one V tile loaded before the loop (no V load / conversion; timing only, wrong output) | does not build: OutOfResources: out of resource: shared memory, Required: 16 ... ource: shared memory, Required: 163840, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x32x8 | tree kernel | 228 (226-230) | +0.0 % | +28.5 % | 251 (251-254) | +0.0 % |
| 8x32x8 | PV 0: copy of the tree kernel (control) | 228 (225-230) | -0.3 % | +28.1 % | 252 (251-254) | +0.4 % |
| 8x32x8 | PV 2: fp32 P x fp32 V, tf32 dot | 313 (311-316) | +37.0 % | +76.0 % | 337 (336-339) | +34.2 % |
| 8x32x8 | PV 3: fp32 P x fp32 V, ieee dot | does not build: OutOfResources: out of resource: shared memory, Required: 13 ... ource: shared memory, Required: 139264, Hardware limit: 101376. Reducing block sizes or `num_stages` may help. | | | | |
| 8x32x8 | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 218 (218-221) | -4.4 % | +22.9 % | 243 (242-245) | -3.5 % |
| 8x32x8 | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 203 (202-205) | -11.1 % | +14.3 % | 227 (226-228) | -9.8 % |

### output error, 240,763 keys, tile 8x64x8

rel-L2 (max abs) of the stage-1 partial outputs [16 heads, 40 splits, 6 rows, 512] and of the final output [6 rows, 16 heads, 512] after stage 2.

| inputs | keys that matter (median) | what | stage 1 vs shipped | final vs shipped | stage 1 vs float64 | final vs float64 | worst single row-head, final vs shipped |
|---|---|---|---|---|---|---|---|
| random | 2148 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (1.5e-01) | 5.3e-02 (1.2e-02) | |
| random | | tree kernel (shipped) | 0 | 0 | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | |
| random | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | 0.0e+00 |
| random | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | 0.0e+00 |
| random | | PV 2: fp32 P x fp32 V, tf32 dot | 1.7e-03 (7.8e-03) | 2.4e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.1e-03 |
| random | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 2.7e-02 (3.0e-02) | 2.3e-02 (2.4e-03) | 2.7e-02 (3.1e-02) | 2.3e-02 (2.5e-03) | 3.6e-02 |
| random | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.7e-03 (7.8e-03) | 2.4e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.1e-03 |
| random | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | 0.0e+00 |
| random | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.7e-03 (7.8e-03) | 2.4e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.1e-03 |
| random | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.9e-03 (7.8e-03) | 2.6e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.2e-03 |
| random | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | 0.0e+00 |
| random | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.7e-03 (7.8e-03) | 2.3e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.0e-03 |
| random | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.7e-03 (7.8e-03) | 2.4e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.1e-03 |
| flat | 240638 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.2e-02 (2.9e-03) | 5.6e-02 (3.6e-04) | |
| flat | | tree kernel (shipped) | 0 | 0 | 2.0e-03 (1.7e-04) | 2.7e-03 (2.8e-05) | |
| flat | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (1.7e-04) | 2.7e-03 (2.8e-05) | 0.0e+00 |
| flat | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (1.7e-04) | 2.7e-03 (2.8e-05) | 0.0e+00 |
| flat | | PV 2: fp32 P x fp32 V, tf32 dot | 2.2e-03 (2.4e-04) | 3.1e-03 (3.1e-05) | 1.7e-03 (1.4e-04) | 2.4e-03 (2.5e-05) | 3.4e-03 |
| flat | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 4.7e-02 (3.4e-03) | 4.9e-02 (4.3e-04) | 4.7e-02 (3.4e-03) | 4.9e-02 (4.3e-04) | 5.3e-02 |
| flat | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.6e-03 |
| flat | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (1.7e-04) | 2.7e-03 (2.8e-05) | 0.0e+00 |
| flat | | PV 8: (e) fp16 operands, acc passed into tl.dot | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.6e-03 |
| flat | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 2.2e-03 (2.4e-04) | 3.1e-03 (3.1e-05) | 1.7e-03 (1.4e-04) | 2.4e-03 (2.5e-05) | 3.5e-03 |
| flat | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (1.7e-04) | 2.7e-03 (2.8e-05) | 0.0e+00 |
| flat | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.6e-03 |
| flat | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.6e-03 |
| sharp | 2 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (4.4e-01) | 5.3e-02 (2.5e-01) | |
| sharp | | tree kernel (shipped) | 0 | 0 | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | |
| sharp | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 0.0e+00 |
| sharp | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 0.0e+00 |
| sharp | | PV 2: fp32 P x fp32 V, tf32 dot | 7.2e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.6e-03 |
| sharp | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 9.1e-03 (1.3e-01) | 1.4e-03 (2.3e-02) | 9.1e-03 (1.3e-01) | 2.1e-03 (2.3e-02) | 1.1e-02 |
| sharp | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| sharp | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 0.0e+00 |
| sharp | | PV 8: (e) fp16 operands, acc passed into tl.dot | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| sharp | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 7.6e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| sharp | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 0.0e+00 |
| sharp | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| sharp | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| planted12 | 486 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (1.8e-01) | 5.3e-02 (1.3e-02) | |
| planted12 | | tree kernel (shipped) | 0 | 0 | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | |
| planted12 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 0.0e+00 |
| planted12 | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 0.0e+00 |
| planted12 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.4e-03 |
| planted12 | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 2.1e-02 (5.7e-02) | 1.3e-02 (2.9e-03) | 2.1e-02 (5.7e-02) | 1.3e-02 (2.9e-03) | 2.0e-02 |
| planted12 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted12 | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 0.0e+00 |
| planted12 | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted12 | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.6e-03 (1.6e-02) | 2.1e-03 (9.8e-04) | 1.7e-03 (8.2e-03) | 2.4e-03 (8.8e-04) | 2.7e-03 |
| planted12 | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 0.0e+00 |
| planted12 | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.4e-03 (1.6e-02) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted12 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted30 | 1 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.5e-01) | 5.3e-02 (2.5e-01) | |
| planted30 | | tree kernel (shipped) | 0 | 0 | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | |
| planted30 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.1e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 1.7e-02 (5.7e-02) | 0.0e+00 (0.0e+00) | 1.7e-02 (5.7e-02) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.1e-03 (3.9e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.1e-03 (3.9e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.2e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (4.5e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.1e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.1e-03 (3.9e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |

### output error, 240,763 keys, tile 8x32x8

rel-L2 (max abs) of the stage-1 partial outputs [16 heads, 40 splits, 6 rows, 512] and of the final output [6 rows, 16 heads, 512] after stage 2.

| inputs | keys that matter (median) | what | stage 1 vs shipped | final vs shipped | stage 1 vs float64 | final vs float64 | worst single row-head, final vs shipped |
|---|---|---|---|---|---|---|---|
| random | 2148 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (1.5e-01) | 5.3e-02 (1.2e-02) | |
| random | | tree kernel | 0 | 0 | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | |
| random | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.9e-03 (5.1e-03) | 2.5e-03 (6.3e-04) | 0.0e+00 |
| random | | PV 2: fp32 P x fp32 V, tf32 dot | 1.7e-03 (7.8e-03) | 2.4e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.1e-03 |
| random | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.7e-03 (7.8e-03) | 2.3e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.2e-03 |
| random | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.7e-03 (7.8e-03) | 2.3e-03 (9.8e-04) | 1.7e-03 (5.1e-03) | 2.4e-03 (5.5e-04) | 3.2e-03 |
| flat | 240638 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.2e-02 (2.9e-03) | 5.6e-02 (3.6e-04) | |
| flat | | tree kernel | 0 | 0 | 2.0e-03 (1.7e-04) | 2.7e-03 (2.9e-05) | |
| flat | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (1.7e-04) | 2.7e-03 (2.9e-05) | 0.0e+00 |
| flat | | PV 2: fp32 P x fp32 V, tf32 dot | 2.2e-03 (2.4e-04) | 3.1e-03 (3.1e-05) | 1.7e-03 (1.4e-04) | 2.4e-03 (2.5e-05) | 3.6e-03 |
| flat | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.5e-03 |
| flat | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 2.1e-03 (2.4e-04) | 3.0e-03 (3.1e-05) | 1.7e-03 (1.3e-04) | 2.4e-03 (2.5e-05) | 3.5e-03 |
| sharp | 2 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (4.4e-01) | 5.3e-02 (2.5e-01) | |
| sharp | | tree kernel | 0 | 0 | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | |
| sharp | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 0.0e+00 |
| sharp | | PV 2: fp32 P x fp32 V, tf32 dot | 7.2e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.6e-03 |
| sharp | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| sharp | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 7.2e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.2e-02) | 1.8e-03 (1.3e-02) | 1.5e-03 |
| planted12 | 486 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (1.8e-01) | 5.3e-02 (1.3e-02) | |
| planted12 | | tree kernel | 0 | 0 | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | |
| planted12 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 0.0e+00 |
| planted12 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted12 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted12 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.4e-03 (7.8e-03) | 1.8e-03 (9.8e-04) | 1.7e-03 (7.8e-03) | 2.4e-03 (8.8e-04) | 2.3e-03 |
| planted30 | 1 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.5e-01) | 5.3e-02 (2.5e-01) | |
| planted30 | | tree kernel | 0 | 0 | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | |
| planted30 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.2e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.1e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.1e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |
| planted30 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.1e-03 (7.8e-03) | 0.0e+00 (0.0e+00) | 1.1e-03 (3.9e-03) | 4.4e-07 (3.8e-06) | 0.0e+00 |

### output error, 32,731 keys, tile 8x64x8

rel-L2 (max abs) of the stage-1 partial outputs [16 heads, 40 splits, 6 rows, 512] and of the final output [6 rows, 16 heads, 512] after stage 2.

| inputs | keys that matter (median) | what | stage 1 vs shipped | final vs shipped | stage 1 vs float64 | final vs float64 | worst single row-head, final vs shipped |
|---|---|---|---|---|---|---|---|
| random | 387 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.9e-01) | 5.2e-02 (3.3e-02) | |
| random | | tree kernel (shipped) | 0 | 0 | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | |
| random | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | 0.0e+00 |
| random | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | 0.0e+00 |
| random | | PV 2: fp32 P x fp32 V, tf32 dot | 1.6e-03 (7.8e-03) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 2.9e-03 |
| random | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 2.4e-02 (6.2e-02) | 1.6e-02 (6.8e-03) | 2.4e-02 (6.0e-02) | 1.6e-02 (5.9e-03) | 3.4e-02 |
| random | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.6e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 3.0e-03 |
| random | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | 0.0e+00 |
| random | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.6e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 3.0e-03 |
| random | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.8e-03 (1.6e-02) | 2.3e-03 (2.0e-03) | 1.7e-03 (9.3e-03) | 2.4e-03 (1.8e-03) | 3.2e-03 |
| random | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | 0.0e+00 |
| random | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.6e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 3.0e-03 |
| random | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.6e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 3.0e-03 |
| flat | 32714 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (8.1e-03) | 5.5e-02 (1.0e-03) | |
| flat | | tree kernel (shipped) | 0 | 0 | 2.0e-03 (5.5e-04) | 2.7e-03 (7.0e-05) | |
| flat | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (5.5e-04) | 2.7e-03 (7.0e-05) | 0.0e+00 |
| flat | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (5.5e-04) | 2.7e-03 (7.0e-05) | 0.0e+00 |
| flat | | PV 2: fp32 P x fp32 V, tf32 dot | 2.2e-03 (9.8e-04) | 3.1e-03 (1.2e-04) | 1.7e-03 (5.2e-04) | 2.4e-03 (7.8e-05) | 3.4e-03 |
| flat | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 4.9e-02 (8.3e-03) | 5.1e-02 (1.1e-03) | 4.9e-02 (8.2e-03) | 5.1e-02 (1.1e-03) | 5.5e-02 |
| flat | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (5.0e-04) | 2.4e-03 (6.5e-05) | 3.4e-03 |
| flat | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (5.5e-04) | 2.7e-03 (7.0e-05) | 0.0e+00 |
| flat | | PV 8: (e) fp16 operands, acc passed into tl.dot | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (5.0e-04) | 2.4e-03 (6.5e-05) | 3.4e-03 |
| flat | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 2.2e-03 (9.8e-04) | 3.1e-03 (1.2e-04) | 1.7e-03 (5.2e-04) | 2.4e-03 (6.2e-05) | 3.6e-03 |
| flat | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (5.5e-04) | 2.7e-03 (7.0e-05) | 0.0e+00 |
| flat | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (5.0e-04) | 2.4e-03 (6.5e-05) | 3.4e-03 |
| flat | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (5.0e-04) | 2.4e-03 (6.5e-05) | 3.4e-03 |
| sharp | 2 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (4.9e-01) | 5.3e-02 (3.4e-01) | |
| sharp | | tree kernel (shipped) | 0 | 0 | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | |
| sharp | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 0.0e+00 |
| sharp | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 0.0e+00 |
| sharp | | PV 2: fp32 P x fp32 V, tf32 dot | 6.6e-04 (1.6e-02) | 2.2e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 2.7e-03 |
| sharp | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 9.0e-03 (1.2e-01) | 2.7e-03 (6.2e-02) | 8.9e-03 (1.3e-01) | 3.0e-03 (5.9e-02) | 4.4e-02 |
| sharp | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 6.7e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| sharp | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 0.0e+00 |
| sharp | | PV 8: (e) fp16 operands, acc passed into tl.dot | 6.7e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| sharp | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 8.3e-04 (1.6e-02) | 2.6e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| sharp | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 0.0e+00 |
| sharp | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 6.7e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| sharp | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 6.7e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| planted12 | 20 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.3e-01) | 5.5e-02 (7.5e-02) | |
| planted12 | | tree kernel (shipped) | 0 | 0 | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | |
| planted12 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | 0.0e+00 |
| planted12 | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | 0.0e+00 |
| planted12 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.4e-03 (1.6e-02) | 9.9e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (4.1e-03) | 1.6e-03 |
| planted12 | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 2.0e-02 (7.0e-02) | 4.9e-03 (7.8e-03) | 2.0e-02 (6.8e-02) | 4.5e-03 (6.4e-03) | 9.3e-03 |
| planted12 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.4e-03 (1.6e-02) | 9.9e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.4e-03 |
| planted12 | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | 0.0e+00 |
| planted12 | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.4e-03 (1.6e-02) | 9.9e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.4e-03 |
| planted12 | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.7e-03 (1.6e-02) | 1.6e-03 (7.8e-03) | 1.7e-03 (9.5e-03) | 2.4e-03 (4.1e-03) | 2.2e-03 |
| planted12 | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | 0.0e+00 |
| planted12 | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.4e-03 (1.6e-02) | 9.8e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.4e-03 |
| planted12 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.4e-03 (1.6e-02) | 9.9e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.4e-03 |
| planted30 | 1 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.3e-01) | 5.4e-02 (2.3e-01) | |
| planted30 | | tree kernel (shipped) | 0 | 0 | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | |
| planted30 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 1: (b) P.to(bf16) x V.to(bf16), fp32 acc | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 5: P.to(e5m2) x V e5m2 (upstream's non-upcast line) | 2.0e-02 (7.0e-02) | 0.0e+00 (0.0e+00) | 2.0e-02 (6.8e-02) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 7: (e) bf16 operands, acc passed into tl.dot | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 8: (e) fp16 operands, acc passed into tl.dot | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 9: (e) fp16 operands, fp16 dot output per tile, fp32 acc across tiles | 1.5e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.5e-03 (9.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 10: (e) bf16 operands, fp16 dot output per tile, fp32 acc across tiles | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 12: (e) fp16 operands with P pre-scaled by 2^12, fp32 acc | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |

### output error, 32,731 keys, tile 8x32x8

rel-L2 (max abs) of the stage-1 partial outputs [16 heads, 40 splits, 6 rows, 512] and of the final output [6 rows, 16 heads, 512] after stage 2.

| inputs | keys that matter (median) | what | stage 1 vs shipped | final vs shipped | stage 1 vs float64 | final vs float64 | worst single row-head, final vs shipped |
|---|---|---|---|---|---|---|---|
| random | 387 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.9e-01) | 5.2e-02 (3.3e-02) | |
| random | | tree kernel | 0 | 0 | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | |
| random | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (7.8e-03) | 2.4e-03 (1.9e-03) | 0.0e+00 |
| random | | PV 2: fp32 P x fp32 V, tf32 dot | 1.5e-03 (7.8e-03) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 2.9e-03 |
| random | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.5e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 2.9e-03 |
| random | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.5e-03 (1.6e-02) | 1.9e-03 (2.0e-03) | 1.7e-03 (7.8e-03) | 2.4e-03 (1.6e-03) | 2.9e-03 |
| flat | 32714 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (8.1e-03) | 5.5e-02 (1.0e-03) | |
| flat | | tree kernel | 0 | 0 | 2.0e-03 (5.5e-04) | 2.7e-03 (8.2e-05) | |
| flat | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 2.0e-03 (5.5e-04) | 2.7e-03 (8.2e-05) | 0.0e+00 |
| flat | | PV 2: fp32 P x fp32 V, tf32 dot | 2.2e-03 (9.8e-04) | 3.1e-03 (1.2e-04) | 1.7e-03 (5.2e-04) | 2.4e-03 (6.5e-05) | 3.5e-03 |
| flat | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (4.9e-04) | 2.4e-03 (6.5e-05) | 3.5e-03 |
| flat | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 2.1e-03 (9.8e-04) | 3.0e-03 (1.2e-04) | 1.7e-03 (4.9e-04) | 2.4e-03 (6.5e-05) | 3.5e-03 |
| sharp | 2 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (4.9e-01) | 5.3e-02 (3.4e-01) | |
| sharp | | tree kernel | 0 | 0 | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | |
| sharp | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 0.0e+00 |
| sharp | | PV 2: fp32 P x fp32 V, tf32 dot | 6.5e-04 (1.6e-02) | 2.1e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 2.7e-03 |
| sharp | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 6.6e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| sharp | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 6.6e-04 (1.6e-02) | 2.3e-04 (7.8e-03) | 1.5e-03 (1.5e-02) | 1.7e-03 (1.4e-02) | 3.1e-03 |
| planted12 | 20 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.3e-01) | 5.5e-02 (7.5e-02) | |
| planted12 | | tree kernel | 0 | 0 | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | |
| planted12 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.8e-03 (8.5e-03) | 2.3e-03 (3.7e-03) | 0.0e+00 |
| planted12 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.3e-03 (1.6e-02) | 9.6e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (4.1e-03) | 1.4e-03 |
| planted12 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.3e-03 (1.6e-02) | 9.5e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.3e-03 |
| planted12 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.3e-03 (1.6e-02) | 9.5e-04 (3.9e-03) | 1.7e-03 (7.8e-03) | 2.3e-03 (3.7e-03) | 1.3e-03 |
| planted30 | 1 | **e5m2 storage of V** (float64, stored V vs the bf16 V) | | | 5.3e-02 (2.3e-01) | 5.4e-02 (2.3e-01) | |
| planted30 | | tree kernel | 0 | 0 | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | |
| planted30 | | PV 0: copy of the tree kernel (control) | 0.0e+00 (0.0e+00) bit-identical | 0.0e+00 (0.0e+00) | 1.6e-03 (8.5e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 2: fp32 P x fp32 V, tf32 dot | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 6: (d) P.to(fp16) x V.to(fp16), fp32 acc | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |
| planted30 | | PV 13: beyond the brief: fp16 for both dots (q, K, P, V in fp16), fp32 acc | 1.3e-03 (1.6e-02) | 0.0e+00 (0.0e+00) | 1.4e-03 (7.8e-03) | 6.2e-08 (5.3e-07) | 0.0e+00 |

