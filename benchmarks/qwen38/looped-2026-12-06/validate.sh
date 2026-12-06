#!/bin/bash
# Issue #43: GPU validation of patch 105 (looped Qwen3.8 on the AWQ INT4 qwen38), served from the port worktree.
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
D=/var/tmp/qwen38-loop; L=$D/validate.log
cd "$REPO" || exit 1
ts() { date +%H:%M:%S; }
vram_free() { for _ in $(seq 1 60); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "${used:-9999}" -lt 1000 ] && break; sleep 5; done; }
arm() { # $1 tag, $2 quality(0/1), rest env
  local tag=$1 q=$2; shift 2
  ( unset CUDA_VISIBLE_DEVICES; setsid nohup env -u ENV_NAME -u SGLANG_DIR PYTHONPATH=/home/letsrtfm/sglang-v100-loop38/python SPEC_DECODE=0 "$@" scripts/launch.sh qwen38 > $D/serve-$tag.log 2>&1 < /dev/null & )
  ok=0; for _ in $(seq 1 240); do curl -s -m 2 localhost:23334/health > /dev/null 2>&1 && { ok=1; break; }; sleep 5; done
  echo "[$(ts)] $tag boot ok=$ok pool=$(grep -a -o "max_total_num_tokens=[0-9]*" $D/serve-$tag.log | head -1) $(grep -a -o "Qwen3.8 loop active: [^,]*" $D/serve-$tag.log | head -1)"
  if [ $ok = 1 ]; then
    echo "[$(ts)] $tag fingerprint $(python3 $D/fingerprint.py 2>&1 | tail -1 | cut -c1-600)"
    ( export PATH="/home/letsrtfm/miniforge3/envs/sglang-v100/bin:$PATH" PYTHONNOUSERSITE=1
      python scripts/bench/bench_long_context.py --port 23334 --name qwen38-$tag --contexts 1024 32768 250000 --prompt-source natural \
        --output $D/bench-$tag.json --tokenizer /home/letsrtfm/AI/models/hf-mattbucci/Qwen3.8-27B-AWQ > $D/bench-$tag.log 2>&1
      echo "[$(ts)] $tag bench rc=$? $(python3 -c "
import json;r=json.load(open('$D/bench-$tag.json'));print([(p['actual_input_tokens'],p['tok_per_sec'],round(p['ttft_ms']/1000,1)) for p in r['context_sweep']])" 2>&1 | tail -1 | cut -c1-300)"
      if [ $q = 1 ]; then
        python -s scripts/eval/eval_and_chart.py --run --port 23334 --tag qwen38-loop-$tag --mmlu-samples 57 --humaneval-samples 30 \
          --labbench-samples 1 --needle-lengths 1024,131072,250000 --mc-budget 2560 --workers 1 > $D/quality-$tag.log 2>&1
        echo "[$(ts)] $tag quality rc=$? $(grep -E '^\s+[0-9.]+%|needle score' $D/quality-$tag.log | tr -s ' ' | tr '\n' ' ')"
      fi )
    echo "[$(ts)] $tag tracebacks=$(grep -a -c Traceback $D/serve-$tag.log)"
  fi
  for pid in $(pgrep -f "sglang.launch_server --model-path"); do kill "$pid"; done; vram_free; sleep 10; }
{
echo "[$(ts)] validate start"
arm stock 1
arm skip 0 QWEN38_LOOP=2 SGLANG_QWEN38_LOOP_DEBUG=skip_passes
arm t2 1 QWEN38_LOOP=2
arm t2-now4a8 0 QWEN38_LOOP=2 SGLANG_AWQ_W4A8_PREFILL_MIN_TOKENS=0
arm t3 0 QWEN38_LOOP=3
echo "[$(ts)] DONE-validate"
} >> "$L" 2>&1
