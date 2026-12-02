### tok/s, accepted tokens per cycle, cycles for the 256 tokens, cycle ms

| arm | 1024: tok/s / acc / cycles / **cycle ms** | 32768: tok/s / acc / cycles / **cycle ms** | 131072: tok/s / acc / cycles / **cycle ms** | 250000: tok/s / acc / cycles / **cycle ms** |
|---|---|---|---|---|
| off | 167.0 / 3.43 / 77 / **20.53** | 166.3 / 3.76 / 70 / **22.59** | 116.1 / 3.36 / 78 / **28.93** | 85.1 / 3.17 / 82 / **37.26** |
| pristine | 166.2 / 3.43 / 77 / **20.63** | 165.9 / 3.76 / 70 / **22.65** | 115.3 / 3.36 / 78 / **29.13** | 84.8 / 3.17 / 82 / **37.39** |
| off (2nd boot) | 166.0 / 3.43 / 77 / **20.65** | 164.8 / 3.76 / 70 / **22.80** | 115.0 / 3.36 / 78 / **29.21** | 84.6 / 3.17 / 82 / **37.48** |
| on, 256 pages | 165.5 / 3.43 / 77 / **20.72** | 164.9 / 3.76 / 70 / **22.78** | 114.8 / 3.14 / 83 / **27.39** | 97.5 / 3.30 / 79 / **33.89** |
| on, 256 pages (2nd boot) | 165.3 / 3.43 / 77 / **20.74** | 164.5 / 3.76 / 70 / **22.84** | 114.7 / 3.14 / 83 / **27.42** | 97.4 / 3.30 / 79 / **33.92** |
| on, 64 pages | 165.4 / 3.43 / 77 / **20.73** | 164.8 / 3.76 / 70 / **22.80** | 120.3 / 3.24 / 80 / **26.91** | 94.7 / 3.15 / 81 / **33.24** |
| on, 512 pages | 165.2 / 3.43 / 77 / **20.75** | 164.5 / 3.76 / 70 / **22.84** | 114.9 / 3.18 / 82 / **27.70** | 99.2 / 3.39 / 77 / **34.17** |
| on, 256 pages, RESELECT=5 | 161.2 / 3.43 / 77 / **21.27** | 161.0 / 3.76 / 70 / **23.34** | 112.7 / 3.14 / 83 / **27.90** | 89.3 / 3.04 / 84 / **33.99** |
| on, 256 pages, dense forced (MIN_KEYS=1e9) | 165.2 / 3.43 / 77 / **20.75** | 164.5 / 3.76 / 70 / **22.84** | 114.6 / 3.36 / 78 / **29.31** | 84.4 / 3.17 / 82 / **37.57** |
| on, 64 pages, MIN_KEYS=0 | 165.5 / 3.43 / 77 / **20.72** | 166.4 / 3.70 / 71 / **22.26** |  |  |

actual input tokens: {1024: 1067, 32768: 32731, 131072: 131891, 250000: 258029}

### cycle ms against the mean of the two off boots

| arm | 1024 | 32768 | 131072 | 250000 |
|---|---|---|---|---|
| off, mean of 2 boots (spread) | 20.59 ms (0.12) | 22.70 ms (0.21) | 29.07 ms (0.28) | 37.37 ms (0.22) |
| pristine | +0.04 ms (+0.2 %) | -0.05 ms (-0.2 %) | +0.06 ms (+0.2 %) | +0.02 ms (+0.1 %) |
| on, 256 pages | +0.12 ms (+0.6 %) | +0.09 ms (+0.4 %) | -1.68 ms (-5.8 %) | -3.48 ms (-9.3 %) |
| on, 256 pages (2nd boot) | +0.15 ms (+0.7 %) | +0.14 ms (+0.6 %) | -1.65 ms (-5.7 %) | -3.45 ms (-9.2 %) |
| on, 64 pages | +0.14 ms (+0.7 %) | +0.10 ms (+0.5 %) | -2.16 ms (-7.4 %) | -4.13 ms (-11.0 %) |
| on, 512 pages | +0.16 ms (+0.8 %) | +0.14 ms (+0.6 %) | -1.37 ms (-4.7 %) | -3.20 ms (-8.6 %) |
| on, 256 pages, RESELECT=5 | +0.68 ms (+3.3 %) | +0.64 ms (+2.8 %) | -1.17 ms (-4.0 %) | -3.37 ms (-9.0 %) |
| on, 256 pages, dense forced (MIN_KEYS=1e9) | +0.16 ms (+0.8 %) | +0.14 ms (+0.6 %) | +0.24 ms (+0.8 %) | +0.20 ms (+0.5 %) |
| on, 64 pages, MIN_KEYS=0 | +0.12 ms (+0.6 %) | -0.43 ms (-1.9 %) |  |  |

### greedy text of the bench requests against `off`

| arm | 1024 | 32768 | 131072 | 250000 |
|---|---|---|---|---|
| pristine | identical, same cycles | identical, same cycles | identical, same cycles | identical, same cycles |
| off (2nd boot) | identical, same cycles | identical, same cycles | identical, same cycles | identical, same cycles |
| on, 256 pages | identical, same cycles | identical, same cycles | differs after 699 of 1350 chars | differs after 883 of 1529 chars |
| on, 256 pages (2nd boot) | identical, same cycles | identical, same cycles | differs after 699 of 1350 chars | differs after 883 of 1529 chars |
| on, 64 pages | identical, same cycles | identical, same cycles | differs after 793 of 1350 chars | differs after 883 of 1529 chars |
| on, 512 pages | identical, same cycles | identical, same cycles | differs after 699 of 1350 chars | differs after 883 of 1529 chars |
| on, 256 pages, RESELECT=5 | identical, same cycles | identical, same cycles | differs after 699 of 1350 chars | differs after 883 of 1529 chars |
| on, 256 pages, dense forced (MIN_KEYS=1e9) | identical, same cycles | identical, same cycles | identical, same cycles | identical, same cycles |
| on, 64 pages, MIN_KEYS=0 | identical, same cycles | identical, cycles 71 vs 70 |  |  |

### fixed-prompt greedy parity against `off` (identical outputs / prompts)

| arm | 8 short prompts (HumanEval) | 8 mid prompts (about 8K tokens of natural text) |
|---|---|---|
| pristine | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| off (2nd boot) | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 256 pages | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 256 pages (2nd boot) | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 64 pages | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 512 pages | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 256 pages, RESELECT=5 | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 256 pages, dense forced (MIN_KEYS=1e9) | 8/8; prompt tokens 80-319 | 8/8; prompt tokens 8993-9968 |
| on, 64 pages, MIN_KEYS=0 | 8/8; prompt tokens 80-319 | 5/8 (differ at chars 516/801, 238/757, 306/633); prompt tokens 8993-9968 |
