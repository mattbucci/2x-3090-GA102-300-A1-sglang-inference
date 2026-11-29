#!/bin/bash
# One arm of the 3090-N tool_choice-none A/B: boot the inkling2-mini preset on :23400 (cache report on),
# run the handoff probe at ~94K (K=1225) and ~157K (K=2158), 8 samples each, plus the prefix-reuse probe at ~157K.
# usage: arm.sh <baseline|patch140>
ARM=$1; D=/var/tmp/inkling2/tcnone; L=$D/$ARM.log; cd /home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
SC=/data/sglang-main-inkling/python/sglang/srt/entrypoints/openai/serving_chat.py
grep -q "tool_choice_none_structural_tag" $SC && HAS=1 || HAS=0
echo "[$(date +%T)] arm=$ARM gate_in_tree=$HAS" >> $L
EXTRA_ARGS="--enable-cache-report" setsid bash scripts/launch.sh inkling2-mini --port 23400 > $D/$ARM-server.log 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -s -m 5 127.0.0.1:23400/v1/models 2>/dev/null | grep -q inkling && break; sleep 10; done
echo "[$(date +%T)] server up" >> $L
source /home/letsrtfm/miniforge3/etc/profile.d/conda.sh; conda activate sglang-main
python $D/tool_choice_none_prefix_probe.py 23400 $D/session-sympy-15011.jsonl $D/omp_handoff_prompt.txt 2158 >> $L 2>&1
for K in 1225 2158; do
  echo "[$(date +%T)] handoff K=$K" >> $L
  python $D/tool_choice_none_handoff_probe.py 23400 $D/session-sympy-15011.jsonl $D/omp_handoff_prompt.txt $K 8 $D/$ARM-K$K.jsonl >> $L 2>&1
done
P=$(pgrep -f "[s]glang.launch_server.*--port 23400" | head -1); [ -n "$P" ] && kill -TERM $P
for i in $(seq 1 60); do pgrep -f "[s]glang.launch_server.*--port 23400" >/dev/null || break; sleep 2; done
echo "[$(date +%T)] DONE" >> $L
