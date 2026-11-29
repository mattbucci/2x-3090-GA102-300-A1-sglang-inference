#!/bin/bash
# Experiment 13 (3090-M): chat-shape follow-up turn tax + hit determinism, one preset at a time on :23334 (Rule 1).
cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
L=/var/tmp/exp13/chain.log; M4=/home/letsrtfm/AI/m4-sglang-inference; OUT=benchmarks/session-endurance; DATE=2026-11-28
source scripts/common.sh >/dev/null 2>&1; activate_conda >/dev/null 2>&1; export PYTHONNOUSERSITE=1
stop() { P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23334" >/dev/null || break; sleep 2; done; }
for PRESET in ${PRESETS:-qwen38 qwen36 inkling2-mini gemma4-31b}; do
  pgrep -f "[s]glang.launch_server" >/dev/null && { echo "[$(date +%T)] ABORT: a server is running" >> $L; break; }
  echo "[$(date +%T)] $PRESET boot" >> $L
  EXTRA_ARGS="--enable-cache-report" setsid bash scripts/launch.sh $PRESET --port 23334 > /var/tmp/exp13/$PRESET-server.log 2>&1 < /dev/null &
  ok=0; for i in $(seq 1 120); do curl -s -m 5 127.0.0.1:23334/v1/models 2>/dev/null | grep -q '"id"' && { ok=1; break; }; sleep 10; done
  [ $ok = 1 ] || { echo "[$(date +%T)] $PRESET did not come up" >> $L; stop; continue; }
  grep -v -i "apikey\|bearer\|api_key" /var/tmp/exp13/$PRESET-server.log | grep -oE "max_mamba_cache_size': [0-9None]+|mamba_radix_cache_strategy': '[a-z_]+'|mamba_scheduler_strategy': '[a-z_]+'|mamba_track_interval': [0-9]+|max_running_requests': [0-9]+|swa_full_tokens_ratio': [0-9.]+" | sort -u > /var/tmp/exp13/$PRESET-cachecfg.txt
  grep -v -i "apikey\|bearer" /var/tmp/exp13/$PRESET-server.log | grep -E "max_total_num_tokens|Mamba Cache is allocated|mamba.*size|full_layer_tokens" | head -4 >> /var/tmp/exp13/$PRESET-cachecfg.txt
  echo "[$(date +%T)] $PRESET up; turn tax" >> $L
  timeout 5400 python $M4/scripts/bench/measure_extend_cost.py --port 23334 --multi-turn --prime-max-tokens 64 \
      --depths 8192,24576,49152 --runs 3 --out $OUT/turn-tax-chat-$PRESET-$DATE.json > /var/tmp/exp13/$PRESET-turntax.log 2>&1
  echo "[$(date +%T)] $PRESET determinism" >> $L
  timeout 5400 python $M4/scripts/eval/probe_multiturn_hit_determinism.py --port 23334 --depths 8192,24576,49152 \
      --out $OUT/multiturn-hit-determinism-$PRESET-$DATE.json > /var/tmp/exp13/$PRESET-determinism.log 2>&1
  stop; echo "[$(date +%T)] $PRESET done" >> $L
done
echo "[$(date +%T)] DONE" >> $L
