#!/bin/bash
# Issue #48: PCIe link checks in the GPU-free gap between two cells of the looped-Qwen3.8 chain.
# The chain waits on /var/tmp/qwen38-loop/NO-PAUSE at its next cycle start; this script runs the checks
# there and removes the file when it is done, so the chain resumes even if nobody is watching.
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
D=/var/tmp/pcie-48; L=$D/window.log; C=/var/tmp/qwen38-loop
PY=/home/letsrtfm/miniforge3/envs/sglang-v100/bin/python
TOOL=$REPO/scripts/pcie_link_errors.py
URL=http://localhost:23334/v1/chat/completions
cd "$REPO" || exit 1
echo $$ > "$D/window.pid"
ts() { date '+%F %T'; }
paused() { local f; for f in "$C"/cycle-*.log; do
    [ "$(grep -E 'PAUSED:|resuming:' "$f" 2>/dev/null | tail -1 | grep -c 'PAUSED:')" = 1 ] && return 0; done; return 1; }
vram_free() { local used; for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${used:-9999}" -lt 1000 ] && return 0; sleep 5; done; return 1; }
watch_start() { # $1 out file, $2 interval, $3 burst
  ( setsid nohup sudo -n sh -c "echo \$\$ > $D/watch.pid; exec python3 $TOOL watch --out $1 --interval $2 --burst $3" >> "$D/watch.out" 2>&1 < /dev/null & )
  sleep 2; }
watch_stop() { local p; p=$(cat "$D/watch.pid" 2>/dev/null)
  if [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "pcie_link_errors.py watch"; then sudo -n kill "$p"; fi
  rm -f "$D/watch.pid"; sleep 2; }
stress() { # $1 tag
  PYTHONNOUSERSITE=1 "$PY" scripts/bench/pcie_link_stress.py --seconds 30 --repeat 2 --json "$D/stress-$1.json"
  local rc=$?; echo "[$(ts)] stress $1 rc=$rc"; return $rc; }
{
echo "[$(ts)] waiting for the chain's boundary pause"
until paused; do
  grep -q "DONE-swe-pairs" "$C/swe-pairs.log" 2>/dev/null && { echo "[$(ts)] chain finished without pausing"; break; }
  sleep 30
done
for _ in $(seq 1 60); do [ "$(sudo -n docker ps -q | wc -l)" = 0 ] && break; sleep 10; done
echo "[$(ts)] gap open: $(sudo -n docker ps -q | wc -l) containers, $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
if vram_free; then
  watch_stop
  echo "[$(ts)] == rate: idle, no server"
  sudo -n python3 "$TOOL" rate --seconds 60 --json "$D/rate-idle-noserver.json"
  echo "[$(ts)] == stress"
  stress 1 || touch "$D/STRESS-FAILED"

  vram_free
  echo "[$(ts)] == boot qwen38 (stock, no draft), logger on during the weight load"
  watch_start "$D/watch-boot.jsonl" 2 0.1
  ( unset CUDA_VISIBLE_DEVICES; setsid nohup env -u ENV_NAME -u SGLANG_DIR SPEC_DECODE=0 scripts/launch.sh qwen38 > "$D/serve-wake.log" 2>&1 < /dev/null & )
  ok=0; for _ in $(seq 1 240); do curl -s -m 2 localhost:23334/health > /dev/null 2>&1 && { ok=1; break; }; sleep 5; done
  watch_stop
  if [ $ok = 1 ]; then
    echo "[$(ts)] server up"
    sleep 60
    echo "[$(ts)] == rate: server up, idle"
    sudo -n python3 "$TOOL" rate --seconds 60 --json "$D/rate-idle-server.json"
    echo "[$(ts)] == wake test: one-token request every 40 s, 90 requests"
    watch_start "$D/watch-wake.jsonl" 2 0.1
    python3 "$D/wake_requests.py" "$URL" "$D/wake-requests.jsonl" 90 40
    watch_stop
    echo "[$(ts)] == rate: back-to-back long generations, 10 min"
    python3 "$D/decode_load.py" "$URL" "$D/decode-load.jsonl" 630 > /dev/null 2>&1 < /dev/null &
    DL=$!
    sleep 20
    ( nvidia-smi dmon -s ut -d 10 -c 60 > "$D/dmon-decode.txt" 2>&1 & )
    sudo -n python3 "$TOOL" rate --seconds 600 --json "$D/rate-decode.json"
    wait "$DL"
  else
    echo "[$(ts)] server BOOT FAILED"
  fi
  for pid in $(pgrep -f "sglang.launch_server --model-path"); do kill "$pid"; done
  vram_free; sleep 10
  if [ -e "$D/RERUN-STRESS" ]; then echo "[$(ts)] == stress, second run"; stress 2; fi
else
  echo "[$(ts)] GPUs not free: checks skipped"
fi
watch_start "$D/watch-lane.jsonl" 2 0.1
rm -f "$C/NO-PAUSE"
echo "[$(ts)] DONE-window"
} >> "$L" 2>&1
