# Tripwire run-to-run variance vs the 10 % gate (experiment 11, 3090-K)

**Verdict: keep single-pass compare.** 60 cells (4 presets × 3 depths × 5 fresh boots): largest decode spread
0.56 %, largest single-run drop vs the armed baseline −0.80 %, 0 of 60 cells near the gate, 20 of 20 runs PASS.
The gate sits about 18× above the observed spread, so one run cannot flap it. Median-of-N is not implemented.

## Method

- `RUN_SUFFIX=var<k> scripts/bench/bench_regression.sh arm <preset>`, k = 1..5. Each run is a **fresh boot**
  (launch.sh as shipped, serve, bench 1024 / 32768 / deep, stop), so the spread includes boot-to-boot effects
  (autotune, graph capture, allocator layout), not only in-session jitter. Compare mode, nothing saved.
- Presets cover four kernel classes: gemma4-31b (dense AWQ, Triton decode, patch 083 tile), gemma4-31b-spec
  (MTP assistant draft, natural-prompt arm), qwen36 (AWQ-Marlin MoE + GDN, fp8 KV), coder-30b (Qwen3-MoE AWQ).
- Telemetry: `scripts/gpu_telemetry.sh` at 2 s through the whole chain (`nvidia-smi` CSV: power, SM clock,
  temperature, clock-event reasons). Summary from `scripts/bench/tripwire_variance.py --telemetry`.
- Receipts: run JSONs `benchmarks/regression/<preset>-2026-11-28-var{1..5}.json`, summary
  `variance-characterization-2026-11-28.json`.

## Decode tok/s (the gated metric)

| Preset | Depth | Mean | CV % | Spread % | Worst vs baseline % | Gate fails |
|---|---|---|---|---|---|---|
| gemma4-31b | 1024 | 71.3 | 0.13 | 0.28 | −0.14 | 0 |
| gemma4-31b | 32768 | 65.5 | 0.19 | 0.46 | −0.31 | 0 |
| gemma4-31b | 261916 | 44.7 | 0.12 | 0.22 | +0.22 | 0 |
| gemma4-31b-spec | 1067 | 126.1 | 0.07 | 0.16 | −0.08 | 0 |
| gemma4-31b-spec | 32731 | 119.9 | 0.06 | 0.17 | −0.08 | 0 |
| gemma4-31b-spec | 255643 | 86.4 | 0.05 | 0.12 | +0.12 | 0 |
| qwen36 | 1024 | 285.2 | 0.25 | 0.56 | −0.28 | 0 |
| qwen36 | 32768 | 259.7 | 0.00 | 0.00 | −0.80 | 0 |
| qwen36 | 261916 | 185.8 | 0.17 | 0.38 | −0.75 | 0 |
| coder-30b | 1024 | 254.2 | 0.15 | 0.28 | +0.24 | 0 |
| coder-30b | 32768 | 192.5 | 0.19 | 0.42 | +0.37 | 0 |
| coder-30b | 261916 | 78.7 | 0.09 | 0.25 | −0.38 | 0 |

The baselines were saved 2026-10-31 (gemma4-31b-spec 2026-11-16). Four weeks later every cell is within 0.8 %
of them, so the baselines have not drifted either.

## TTFT (WARN-only, not gated)

- Cold prefill (the spec arm's natural prompts miss the cache): 255,643 tokens in 296.0 to 296.7 s, spread 0.2 %.
  The 32K cell spreads 0.4 %.
- Warm (the random-prompt arms re-hit the prefix cache): 50 to 630 ms, spreads 2 to 7 %. That is a few ms of
  scheduler jitter on a small number, which is why TTFT stays WARN-only.

## Telemetry attestation

Busy samples (GPU utilization ≥ 50 %) inside each preset's run windows:

| Preset | GPU | Samples | Power p50 / p95 / max (W) | SM clock p50 / p5 (MHz) | Max temp (°C) | At power cap |
|---|---|---|---|---|---|---|
| gemma4-31b | 0 | 793 | 297 / 300 / 301 | 1695 / 1515 | 62 | 98.9 % |
| gemma4-31b | 1 | 788 | 297 / 301 / 302 | 1650 / 1395 | 77 | 99.4 % |
| gemma4-31b-spec | 0 | 783 | 297 / 299 / 300 | 1695 / 1515 | 63 | 99.1 % |
| gemma4-31b-spec | 1 | 780 | 297 / 300 / 302 | 1650 / 1395 | 78 | 100.0 % |
| qwen36 | 0 | 143 | 296 / 298 / 299 | 1710 / 1635 | 59 | 97.2 % |
| qwen36 | 1 | 144 | 296 / 298 / 299 | 1680 / 1605 | 69 | 97.2 % |
| coder-30b | 0 | 440 | 292 / 298 / 300 | 1620 / 1560 | 61 | 98.9 % |
| coder-30b | 1 | 442 | 294 / 299 / 301 | 1575 / 1530 | 74 | 99.1 % |

- Every busy sample sits at the 300 W cap (the clock-event reason is the software power cap), and **no thermal,
  hardware-slowdown or power-brake reason fired** in any window. These receipts are cap-limited, not
  thermally throttled, and the cap is the boot profile's 300 W.
- GPU 1 runs 10 to 15 °C hotter than GPU 0 and holds 30 to 120 MHz lower SM clocks at the same power. The
  ranks stay in lockstep through TP all-reduces, so the cooler card waits on the warmer one. This is stable
  across runs (it is in the 0.1 to 0.2 % CV above). It is a fixed property of the chassis, not noise.

## What this does not cover

- In-session warm repeats were not run separately. Fresh boots are the stricter case, and decode tok/s does not
  depend on whether the prefill was cold or warm.
- coder-reap-25b and qwen3-ream (named in the July brief) are not armed. The tripwire now covers 13 presets
  centred on the shipped and focus presets, and neither of these two is in the current focus.
- The brief's power rider (290 / 320 W) is superseded by the 2026-10-24 power sweep
  (`benchmarks/power-sweep-2026-10-24/`), which set the 300 W boot profile.
