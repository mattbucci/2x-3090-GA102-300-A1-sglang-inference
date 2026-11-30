# Fleet chart and power refresh (2026-11-29)

Every chart preset, as shipped, plain arm (`SPEC_DECODE=0` on the three presets that ship a draft), one boot per
preset: the 10-point depth sweep at the 300 W ship cap, then again at 400 W from the same boot. 17 presets, no boot
failures. The previous curves (2026-10-31) predated the November decode levers.

- `benchmarks/<slug>/results.json` and `results-300w.json`: the 300 W sweep; `results-400w.json`: the 400 W sweep.
- 400 W against 300 W: 0 to 3 % at 1K (the Coder / REAM MoE presets within +/-2 %), 1 to 6 % at 256K (largest on
  Coder-30B and its REAP / REAM variants and on Gemma 4 12B).
- Draft speeds are not in these sweeps (random prompts are not a draft instrument); the decode bar chart adds them
  from the natural-text tripwire arms.

`campaign.sh` is the driver, `campaign.log` its per-preset 1K and deep readings.
