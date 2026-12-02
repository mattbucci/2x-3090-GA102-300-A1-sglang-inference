#!/bin/bash
# usage: suite.sh <arm> [phases...] -- the issue #37 measurement suite against the server on :23334.
# Phases (default all, in this order): greedy caps turns followups fanout
set -u
ARM="$1"; shift
PHASES="${*:-greedy caps turns followups fanout}"
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
R="$REPO/benchmarks/inkling2/multi-slot-prefill-graphs-2026-12-02"
LOGDIR=/var/tmp/ink-prefill-graph-1202
cd "$REPO" || exit 1
source scripts/common.sh && activate_conda && setup_nvidia_env >/dev/null 2>&1
export PYTHONNOUSERSITE=1
PORT=23334
mark() { printf '%s\t%s\n' "$(date +%s.%N)" "$1" >> "$LOGDIR/$ARM-phases.tsv"; echo "=== $(date +%T) $1"; }
flush() { curl -s -m 60 -X POST "http://127.0.0.1:$PORT/flush_cache" >/dev/null; sleep 2; }
for phase in $PHASES; do
    case "$phase" in
        greedy)
            mark greedy
            python "$R/greedy_gate.py" --port $PORT --label "$ARM" --out "$R/$ARM-greedy.json"
            mark rows
            python "$R/prefill_row_gate.py" --port $PORT --label "$ARM" --out "$R/$ARM-rows.json" ;;
        caps)
            mark caps
            python scripts/eval/validate_capabilities.py --port $PORT --save "$R/$ARM-capabilities.json" > "$R/$ARM-capabilities.log" 2>&1
            echo "validate_capabilities rc=$?"; tail -12 "$R/$ARM-capabilities.log" ;;
        turns)
            flush; mark turns
            python scripts/bench/measure_extend_cost.py --port $PORT --depths 10000,32768,131072 --suffix-tokens 1,64,256 \
                --runs 5 --label "$ARM" --out "$R/$ARM-turns.json" > "$R/$ARM-turns.log" 2>&1
            echo "turns rc=$?"; sed -n '/EXTEND COST SUMMARY/,$p' "$R/$ARM-turns.log" ;;
        followups)
            flush; mark followups-sync
            python "$R/concurrent_followups.py" --port $PORT --depth 10000 --conc 4,16 --suffix-tokens 1,64 --rounds 5 \
                --label "$ARM" --out "$R/$ARM-followups-sync.json"
            flush; mark followups-bg15
            python "$R/concurrent_followups.py" --port $PORT --depth 10000 --conc 1,4 --suffix-tokens 1,64 --rounds 10 \
                --background 15 --label "$ARM" --out "$R/$ARM-followups-bg15.json"
            sleep 10 ;;
        fanout)
            flush; mark fanout-conc
            python benchmarks/inkling2/upstream-main-2026-11-29/conc.py $PORT 16,24,31 | tee "$R/$ARM-conc.log"
            flush; mark fanout-conc-ctx
            python benchmarks/inkling2/upstream-main-2026-11-29/conc_ctx.py $PORT 16,24,31 8000 | tee "$R/$ARM-conc-ctx.log" ;;
    esac
done
mark end
python "$R/logscan.py" "$ARM" --json "$R/$ARM-boot-and-batches.json"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$LOGDIR/$ARM-gpu-end.csv"; cat "$LOGDIR/$ARM-gpu-end.csv"
