#!/bin/bash
# Acceptance sample at depth (accept_probe.py): one boot per arm. usage: chain2.sh <arm> ...
cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
unset CUDA_VISIBLE_DEVICES
R=benchmarks/profiling/gemma4-31b-mtp-draft-toppages-2026-12-02
L=$R/chain.log; D=$R/runs; S=/var/tmp/mtp-toppages-1202
mkdir -p $D $S
F='apikey|api-key|bearer|api_key|Authorization|server_args'
source scripts/common.sh >/dev/null 2>&1; activate_conda >/dev/null 2>&1; setup_nvidia_env >/dev/null 2>&1; export PYTHONNOUSERSITE=1
stop() { local P; P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || break; sleep 2; done; }
up() { sleep 45; for i in $(seq 1 150); do curl -s -m 5 127.0.0.1:23334/v1/models 2>/dev/null | grep -q '"id"' && return 0
  pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || return 1; sleep 10; done; return 1; }
for A in "$@"; do
  pgrep -f "[s]glang.launch_server" >/dev/null && { echo "[$(date +%T)] ABORT before $A: a server is running" >> $L; break; }
  E=()
  case $A in
    acc-off|acc-off2) ;;
    acc-on256) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256) ;;
    acc-on64)  E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=64) ;;
    acc-on512) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=512) ;;
    acc-on256r5) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_RESELECT=5) ;;
    *) echo "[$(date +%T)] unknown arm $A" >> $L; continue ;;
  esac
  echo "[$(date +%T)] $A start env: ${E[*]}" >> $L
  env "${E[@]}" EXTRA_ARGS="--enable-cache-report --decode-log-interval 1" setsid bash scripts/launch.sh gemma4-31b --port 23334 > $S/$A-server.log 2>&1 < /dev/null &
  if up; then
    timeout 5400 python $R/accept_probe.py 23334 $D/$A-accept.json > $D/$A-accept.log 2>&1
    echo "[$(date +%T)] $A accept probe rc=$? rows $(python3 -c "import json; r=json.load(open('$D/$A-accept.json')); print(len(r), [(x['depth'], x['prompt_tokens'], x['cached_tokens'], x['tok_per_sec']) for x in r[::4]])" 2>&1 | cut -c1-300) cycles (n, accepted/cycle) $(python3 /var/tmp/up1129/accept.py $S/$A-server.log 16) | tracebacks $(grep -c Traceback $S/$A-server.log) | selection-active lines: $(grep -viE "$F" $S/$A-server.log | grep -c 'selection active')" >> $L
    grep -viE "$F" $S/$A-server.log | grep -E 'mtp-draft-toppages' | cut -c1-900 > $D/$A-toppages-lines.log
    grep -viE "$F" $S/$A-server.log | grep -E 'Decode batch|Prefill batch' | cut -c1-400 > $S/$A-batch-lines.log
  else
    echo "[$(date +%T)] $A boot FAILED: $(grep -viE "$F" $S/$A-server.log | grep -E 'Error|Exception' | grep -v NCCL | tail -2 | cut -c1-300)" >> $L
  fi
  stop; sleep 10
done
echo "[$(date +%T)] DONE2 ($*)" >> $L
