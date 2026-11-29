#!/bin/bash
# Patched server: capability probe + short none probe; then baseline server: short none probe. Leaves the hunk applied.
D=/var/tmp/inkling2/tcnone; L=$D/caps.log; cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
SC=/data/sglang-main-inkling/python/sglang/srt/entrypoints/openai/serving_chat.py
boot() { EXTRA_ARGS="--enable-cache-report" setsid bash scripts/launch.sh inkling2-mini --port 23400 > $D/$1-server2.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do curl -s -m 5 127.0.0.1:23400/v1/models 2>/dev/null | grep -q inkling && break; sleep 10; done; }
stop() { P=$(pgrep -f "[s]glang.launch_server.*--port 23400" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23400" >/dev/null || break; sleep 2; done; }
source scripts/common.sh >/dev/null 2>&1; activate_conda >/dev/null 2>&1; export PYTHONNOUSERSITE=1
echo "[$(date +%T)] patched gate=$(grep -c tool_choice_none_structural_tag $SC)" >> $L; boot patched
python scripts/eval/validate_capabilities.py --port 23400 --skip-audio --skip-video >> $L 2>&1
python $D/short_probe.py 23400 8 4096 $D/short-patched.jsonl >> $L 2>&1
stop
cd /data/sglang-main-inkling && git apply -R $D/serving_chat-hunk.diff; cd - >/dev/null
echo "[$(date +%T)] baseline gate=$(grep -c tool_choice_none_structural_tag $SC)" >> $L; boot baseline
python $D/short_probe.py 23400 8 4096 $D/short-baseline.jsonl >> $L 2>&1
stop
cd /data/sglang-main-inkling && git apply $D/serving_chat-hunk.diff; echo "[$(date +%T)] restored gate=$(grep -c tool_choice_none_structural_tag $SC)" >> $L
echo "[$(date +%T)] DONE" >> $L
