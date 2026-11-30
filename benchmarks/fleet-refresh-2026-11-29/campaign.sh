#!/bin/bash
# Chart + power refresh 2026-11-29: every chart preset, as shipped, plain arm, one boot per preset: the 10-point depth
# sweep at 300 W (ship cap) -> results.json (+ results-300w.json, the same-boot companion), then again at 400 W ->
# results-400w.json. The 10-31 curves predate the November decode levers. PAUSE file in $D holds between presets.
D=/var/tmp/chart-refresh-2026-11-29
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
cd "$REPO" || exit 1
unset CUDA_VISIBLE_DEVICES
source scripts/common.sh; activate_conda; setup_nvidia_env
source $D/list.txt; LIST="$LIST inkling2-mini|inkling2-mini"
setpl() { sudo -n nvidia-smi -i 0 -pl $1 >/dev/null; sudo -n nvidia-smi -i 1 -pl $1 >/dev/null; }
trap 'setpl 300' EXIT
dimm() { sensors -j 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print(max(s["spd5118-i2c-12-50"]["temp1"]["temp1_input"], s["spd5118-i2c-12-52"]["temp1"]["temp1_input"]))'; }
gpumax() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | sort -n | tail -1; }
guard() { for i in $(seq 1 60); do d=$(dimm); g=$(gpumax); awk -v d="$d" -v g="$g" 'BEGIN{exit !(d<56 && g<80)}' && return 0; echo "  guard: DIMM $d GPU $g -- cooling 10 s"; sleep 10; done; echo "  guard: timed out, proceeding"; }
kill_server() { local P; P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -TERM $P
  for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ "$u" -lt 1500 ] && return 0; sleep 2; done
  P=$(pgrep -f "[s]glang.launch_server.*--port 23334" | head -1); [ -n "$P" ] && kill -KILL $P; sleep 5; }
sweep() { python scripts/bench/bench_long_context.py --name "$P" --tokenizer "$TOK" --output "$1" > "$2" 2>&1; local rc=$?
  n=$(grep -cE 'tok/s' "$2"); echo "  $3 rc=$rc $n points; 1K: $(grep -E 'ctx= *1024' "$2" | grep -oE '[0-9.]+ tok/s'); deep: $(grep -E 'ctx=' "$2" | grep 'tok/s' | tail -1 | cut -c1-70)"; [ $rc = 0 ] && [ "$n" -ge 6 ]; }
for ent in $LIST; do
  while [ -f $D/PAUSE ]; do sleep 30; done
  P=${ent%%|*}; SLUG=${ent##*|}
  [ -s benchmarks/$SLUG/results-400w.json ] && grep -qE '"timestamp": "2026-11-(29 (1[7-9]|2[0-3])|30)' benchmarks/$SLUG/results-400w.json && { echo "[$(date +%T)] $P already done, skip"; continue; }
  echo "[$(date +%T)] === $P ($SLUG) === gpu max $(gpumax) C, DIMM $(dimm) C"
  curl -sf -m 2 http://127.0.0.1:23334/health >/dev/null 2>&1 && { echo "  ERROR: a server already answers -- aborting"; break; }
  setpl 300
  SD=""; case $P in flint|gemma4-31b|inkling2-mini) SD="SPEC_DECODE=0";; esac  # only the default-draft presets; elsewhere a set SPEC_DECODE turns a draft ON
  setsid bash -c "cd $REPO && env $SD PORT=23334 scripts/launch.sh $P > $D/$P.server.log 2>&1" </dev/null >/dev/null 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 3 http://127.0.0.1:23334/health >/dev/null 2>&1 && { ok=1; break; }; [ $i -gt 12 ] && ! pgrep -f "[s]glang.launch_server" >/dev/null && break; sleep 5; done
  [ $ok = 1 ] || { echo "  BOOT_FAILED $P: $(grep -viE 'apikey|api-key|bearer|api_key|Authorization|server_args' $D/$P.server.log | grep -E 'Error|Exception' | grep -v NCCL | tail -1 | cut -c1-160)"; kill_server; continue; }
  TOK=$(curl -sf http://127.0.0.1:23334/get_model_info | python3 -c "import json,sys; print(json.load(sys.stdin)['model_path'])")
  if sweep "$D/$P.300w.json" "$D/$P.300w.log" 300W; then
    cp "$D/$P.300w.json" benchmarks/$SLUG/results.json; cp "$D/$P.300w.json" benchmarks/$SLUG/results-300w.json
    setpl 400; guard
    sweep "$D/$P.400w.json" "$D/$P.400w.log" 400W && cp "$D/$P.400w.json" benchmarks/$SLUG/results-400w.json
    setpl 300
  fi
  kill_server
  echo "[$(date +%T)] done $P"
done
setpl 300
echo "CAMPAIGN_DONE $(date)"
