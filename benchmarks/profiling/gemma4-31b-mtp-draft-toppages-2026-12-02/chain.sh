#!/bin/bash
# Serving chain for the draft-only top-pages read (SGLANG_MTP_DRAFT_TOPK_PAGES) on gemma4-31b MTP.
# usage: chain.sh <arm> [<arm> ...]   arms are defined in the case below; one boot per arm, appended to chain.log.
cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
unset CUDA_VISIBLE_DEVICES
R=benchmarks/profiling/gemma4-31b-mtp-draft-toppages-2026-12-02
L=$R/chain.log; D=$R/runs; S=/var/tmp/mtp-toppages-1202   # server logs stay out of the repo (their server_args line may hold keys)
mkdir -p $D $S
F='apikey|api-key|bearer|api_key|Authorization|server_args'
source scripts/common.sh >/dev/null 2>&1; activate_conda >/dev/null 2>&1; setup_nvidia_env >/dev/null 2>&1; export PYTHONNOUSERSITE=1
stop() { local P; P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || break; sleep 2; done; }
up() { sleep 45; for i in $(seq 1 150); do curl -s -m 5 127.0.0.1:23334/v1/models 2>/dev/null | grep -q '"id"' && return 0
  pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || return 1; sleep 10; done; return 1; }
EAGER="--cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled"
for A in "$@"; do
  pgrep -f "[s]glang.launch_server" >/dev/null && { echo "[$(date +%T)] ABORT before $A: a server is running" >> $L; break; }
  E=(); CTX="1024 32768 131072 250000"; PAR="short mid"
  case $A in
    off|off2|off3|pristine) ;;   # pristine = the off arm run by chain3.sh with the backed-up tree files restored
    plain)      E+=(SPEC_DECODE=0); CTX="1024 32768" ;;   # no draft at all: the target's own greedy decode
    on256|on256b|on256c) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256) ;;
    on64)       E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=64) ;;
    on512)      E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=512) ;;
    on256r5)    E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_RESELECT=5) ;;
    on256dense) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_MIN_KEYS=1000000000) ;;
    on64min0)   E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=64 SGLANG_MTP_DRAFT_TOPK_MIN_KEYS=0); CTX="1024 32768" ;;
    dbg-graph)  E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_DEBUG=1); CTX="1024 131072"; PAR="" ;;
    dbg-eager)  E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_DEBUG=1 _ENV_GEMMA_GRAPH="$EAGER"); CTX="131072"; PAR="" ;;
    dbg-eager-r5) E+=(SGLANG_MTP_DRAFT_TOPK_PAGES=256 SGLANG_MTP_DRAFT_TOPK_RESELECT=5 SGLANG_MTP_DRAFT_TOPK_DEBUG=1 _ENV_GEMMA_GRAPH="$EAGER"); CTX="131072"; PAR="" ;;
    old069)     E+=(SGLANG_DECODE_TOPK_DEBUG=1 _ENV_GEMMA_GRAPH="$EAGER" _ENV_GEMMA_TOPK="--decode-topk-pages 256 --decode-topk-page-size 64"); CTX="32768"; PAR="" ;;
    *) echo "[$(date +%T)] unknown arm $A" >> $L; continue ;;
  esac
  echo "[$(date +%T)] $A start env: ${E[*]} | gpu free MiB before boot: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ')" >> $L
  env "${E[@]}" EXTRA_ARGS="--enable-cache-report --decode-log-interval 1" setsid bash scripts/launch.sh gemma4-31b --port 23334 > $S/$A-server.log 2>&1 < /dev/null &
  if up; then
    echo "[$(date +%T)] $A up | gpu free MiB after boot: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ') | $(grep -viE "$F" $S/$A-server.log | grep -oE '\[mtp-draft-toppages\] ON[^$]*' | head -1 | cut -c1-240)" >> $L
    MP=$(curl -s 127.0.0.1:23334/get_model_info | python3 -c "import json,sys; print(json.load(sys.stdin).get('model_path',''))")
    timeout 5400 python $R/bench_capture.py $D/$A-texts.json --port 23334 --name gemma4-31b-toppages-$A --prompt-source natural \
      --contexts $CTX --output-tokens 256 --output $D/$A-bench.json --tokenizer "$MP" > $D/$A-bench.log 2>&1
    RC=$?; N=$(echo $CTX | wc -w)
    echo "[$(date +%T)] $A bench rc=$RC (actual_input_tokens, tok/s, ttft ms) $(python3 -c "import json; print([(x.get('actual_input_tokens'), x.get('tok_per_sec'), round(x.get('ttft_ms', 0))) for x in json.load(open('$D/$A-bench.json'))['context_sweep']])" 2>&1 | cut -c1-260) cycles (n, accepted/cycle) $(python3 /var/tmp/up1129/accept.py $S/$A-server.log $N) | gpu free MiB: $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr '\n' ' ')" >> $L
    for P in $PAR; do
      echo "[$(date +%T)] $A parity $P: $(timeout 1800 python $R/parity_probe.py 23334 $P $D/$A-parity-$P.json 2>&1 | tail -1 | cut -c1-240)" >> $L
    done
    echo "[$(date +%T)] $A server log: tracebacks $(grep -c Traceback $S/$A-server.log) | toppages lines: $(grep -viE "$F" $S/$A-server.log | grep -c 'mtp-draft-toppages') | selection-active lines: $(grep -viE "$F" $S/$A-server.log | grep -c 'selection active')" >> $L
    grep -viE "$F" $S/$A-server.log | grep -E 'mtp-draft-toppages|decode-topk debug' | cut -c1-900 > $D/$A-toppages-lines.log
    grep -viE "$F" $S/$A-server.log | grep -E 'Decode batch|Prefill batch' | cut -c1-400 > $S/$A-batch-lines.log
  else
    echo "[$(date +%T)] $A boot FAILED: $(grep -viE "$F" $S/$A-server.log | grep -E 'Error|Exception' | grep -v NCCL | tail -2 | cut -c1-300)" >> $L
  fi
  stop; sleep 10
done
echo "[$(date +%T)] DONE ($*)" >> $L
