#!/bin/bash
# usage: boot.sh <arm> -- boots inkling2-mini on :23334 for one arm of the issue #37 A/B and waits for /health.
# Arms (launch.sh untouched; everything goes through its env hooks):
#   one-slot        the preset as shipped (1 slot, prefill graphs 1..256, one request slot)
#   one-slot-off    the one-slot preset with its prefill graphs disabled (the eager reference of the shipped graphs)
#   team32-off      INKLING_TEAM=32 as shipped (prefill graphs disabled)
#   team32-fail     INKLING_TEAM=32 + the preset's prefill-graph flags, tree switch off (today's capture failure)
#   team32-bs1      INKLING_TEAM=32 + prefill graphs with ONE request slot (full_prefill_max_req 1; flags only)
#   team32-multiN   INKLING_TEAM=32 + prefill graphs with N request slots, device-built block tables
#                   (SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1)
# A suffix after the arm name (team32-off.r2) only names the log.
set -u
ARM="$1"
LOGDIR=/var/tmp/ink-prefill-graph-1202
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1
if pgrep -f "[s]glang.launch_server" >/dev/null; then echo "a server is already up"; exit 1; fi
source scripts/common.sh && activate_conda && setup_nvidia_env
unset CUDA_VISIBLE_DEVICES
export PYTHONNOUSERSITE=1
BUCKETS="${BUCKETS:-1 2 4 8 16 32 64 128 256}"
GRAPH_ON="--cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill full --cuda-graph-bs-prefill $BUCKETS --cuda-graph-max-bs-prefill 1"
case "${ARM%%.*}" in
    one-slot) ;;
    one-slot-off) export _ENV_CUDA_GRAPH="--cuda-graph-max-bs-decode 1 --cuda-graph-backend-prefill disabled" ;;
    team32-off) export INKLING_TEAM=32 ;;
    team32-fail) export INKLING_TEAM=32 _ENV_CUDA_GRAPH="$GRAPH_ON" ;;
    team32-bs1)
        export INKLING_TEAM=32 _ENV_CUDA_GRAPH="$GRAPH_ON"
        export OVERRIDE_ARGS='--cuda-graph-config {"prefill":{"full_prefill_max_req":1}}' ;;
    team32-multi*)
        N="${ARM%%.*}"; N="${N#team32-multi}"
        export INKLING_TEAM=32 _ENV_CUDA_GRAPH="$GRAPH_ON" SGLANG_INKLING2_AMPERE_PREFILL_GRAPH_MULTI=1
        export OVERRIDE_ARGS="--cuda-graph-config {\"prefill\":{\"full_prefill_max_req\":$N}}" ;;
    *) echo "unknown arm $ARM"; exit 1 ;;
esac
export EXTRA_ARGS="--enable-cache-report"
LOG="$LOGDIR/$ARM-server.log"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$LOGDIR/$ARM-gpu-before.csv"
date +%s.%N > "$LOGDIR/$ARM-boot-start"
setsid nohup scripts/launch.sh inkling2-mini --port 23334 > "$LOG" 2>&1 < /dev/null &
for i in $(seq 1 240); do
    sleep 5
    if curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health 2>/dev/null | grep -q 200; then
        date +%s.%N > "$LOGDIR/$ARM-boot-ready"
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$LOGDIR/$ARM-gpu-ready.csv"
        echo "READY after $(( i * 5 )) s"; exit 0
    fi
    if ! pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null; then
        echo "SERVER EXITED after $(( i * 5 )) s"; exit 2
    fi
done
echo "TIMEOUT"; exit 3
