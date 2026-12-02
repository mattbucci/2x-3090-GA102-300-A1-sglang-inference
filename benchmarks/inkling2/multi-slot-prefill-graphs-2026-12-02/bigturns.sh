#!/bin/bash
# usage: bigturns.sh <arm> -- exploratory: follow-ups of about 400 and 900 new tokens (the fan-out's median prefill
# batch is about 600 tokens), then the fan-out shape at 16 and 24, against the server on :23334.
set -u
ARM="$1"
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
R="$REPO/benchmarks/inkling2/multi-slot-prefill-graphs-2026-12-02"
LOGDIR=/var/tmp/ink-prefill-graph-1202
cd "$REPO" || exit 1
source scripts/common.sh && activate_conda && setup_nvidia_env >/dev/null 2>&1
export PYTHONNOUSERSITE=1
mark() { printf '%s\t%s\n' "$(date +%s.%N)" "$1" >> "$LOGDIR/$ARM-phases.tsv"; echo "=== $(date +%T) $1"; }
flush() { curl -s -m 60 -X POST "http://127.0.0.1:23334/flush_cache" >/dev/null; sleep 2; }
flush; mark rows
python "$R/prefill_row_gate.py" --port 23334 --label "$ARM" --out "$R/$ARM-rows.json"
flush; mark bigturns
python scripts/bench/measure_extend_cost.py --port 23334 --depths 10000,32768 --suffix-tokens 64,400,900 --runs 5 \
    --label "$ARM" --out "$R/$ARM-bigturns.json" > "$R/$ARM-bigturns.log" 2>&1
sed -n '/EXTEND COST SUMMARY/,$p' "$R/$ARM-bigturns.log"
flush; mark followups-bg15
python "$R/concurrent_followups.py" --port 23334 --depth 10000 --conc 1 --suffix-tokens 400,900 --rounds 10 \
    --background 15 --label "$ARM" --out "$R/$ARM-bigfollowups-bg15.json"
sleep 10
flush; mark fanout-conc
python benchmarks/inkling2/upstream-main-2026-11-29/conc.py 23334 16,24,31 | tee "$R/$ARM-conc.log"
flush; mark fanout-conc-ctx
python benchmarks/inkling2/upstream-main-2026-11-29/conc_ctx.py 23334 16,24 8000 | tee "$R/$ARM-conc-ctx.log"
mark end
python "$R/logscan.py" "$ARM" --json "$R/$ARM-boot-and-batches.json"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
