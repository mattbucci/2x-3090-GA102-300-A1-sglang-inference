#!/bin/bash
# Boot the shipped gemma4-31b preset once with the K/V capture hook on PYTHONPATH (no tree edit), send one
# natural-text request, stop the server by its single pid. usage: capture_chain.sh <capture-dir> <chars>
cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
unset CUDA_VISIBLE_DEVICES
R=benchmarks/profiling/gemma4-31b-v-from-k-feasibility-2026-12-02
CAP=$1; CHARS=${2:-203000}; L=$CAP/chain.log
mkdir -p $CAP
source scripts/common.sh >/dev/null 2>&1; activate_conda >/dev/null 2>&1; setup_nvidia_env >/dev/null 2>&1; export PYTHONNOUSERSITE=1
stop() { local P; P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || break; sleep 2; done; }
up() { sleep 45; for i in $(seq 1 150); do curl -s -m 5 127.0.0.1:23334/v1/models 2>/dev/null | grep -q '"id"' && return 0
  pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || return 1; sleep 10; done; return 1; }
pgrep -f "[s]glang.launch_server" >/dev/null && { echo "[$(date +%T)] ABORT: a server is running" >> $L; exit 1; }
echo "[$(date +%T)] boot | gpu free MiB: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ')" >> $L
GEMMA_VK_CAPTURE_DIR=$CAP GEMMA_VK_LAYERS=5,29,59 \
  GEMMA_VK_C='{"5": 0.0615234375, "29": 0.0625, "59": 0.06005859375}' \
  PYTHONPATH=$PWD/$R/capture_hook EXTRA_ARGS="--enable-cache-report" \
  setsid bash scripts/launch.sh gemma4-31b --port 23334 > $CAP/server.log 2>&1 < /dev/null &
if up; then
  echo "[$(date +%T)] up | gpu free MiB: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ')" >> $L
  echo "[$(date +%T)] request: $(timeout 1800 python $R/capture_request.py 23334 $CHARS $CAP/request.json 2>&1 | tail -1 | cut -c1-300)" >> $L
  echo "[$(date +%T)] hook lines: $(cat $CAP/hook-*.jsonl 2>/dev/null | wc -l) errors: $(cat $CAP/hook-*.jsonl 2>/dev/null | grep -c hook_error) files: $(ls $CAP/cap-*.pt 2>/dev/null | wc -l)" >> $L
else
  echo "[$(date +%T)] boot FAILED: $(grep -viE 'apikey|api-key|bearer|api_key|Authorization|server_args' $CAP/server.log | grep -E 'Error|Exception' | grep -v NCCL | tail -2 | cut -c1-300)" >> $L
fi
stop; sleep 5
echo "[$(date +%T)] DONE | servers left: $(pgrep -f '[s]glang.launch_server' | wc -l)" >> $L
