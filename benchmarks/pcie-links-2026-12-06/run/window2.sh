#!/bin/bash
# Issue #48, second step in the same GPU-free gap: does the driver's "prefer maximum performance" power mode keep
# the PCIe links at full speed when the cards are idle? That would be the NVIDIA counterpart of the R9700 rig's
# pinned link (no parking at 2.5 GT/s, no retrain at every idle-to-busy turn).
# Runs after window.sh. The chain is held by the pause file, which is immutable until this script releases it,
# so window.sh's own rm does not start the chain early. The mode is put back to adaptive before the release:
# the next SWE cell is the pair of the one that ran before the gap and must see the same link behaviour.
REPO=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference
D=/var/tmp/pcie-48; L=$D/window2.log; C=/var/tmp/qwen38-loop
PY=/home/letsrtfm/miniforge3/envs/sglang-v100/bin/python
TOOL=$REPO/scripts/pcie_link_errors.py
cd "$REPO" || exit 1
echo $$ > "$D/window2.pid"
ts() { date '+%F %T'; }
state() { echo "[$(ts)] state ($1): $(nvidia-smi --query-gpu=index,pstate,pcie.link.gen.gpucurrent,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory,memory.used --format=csv,noheader | tr '\n' '|')"; }
watch_start() { # $1 out file
  ( setsid nohup sudo -n sh -c "echo \$\$ > $D/watch.pid; exec python3 $TOOL watch --out $1 --interval 2 --burst 0.1" >> "$D/watch.out" 2>&1 < /dev/null & )
  sleep 2; }
watch_stop() { local p; p=$(cat "$D/watch.pid" 2>/dev/null)
  if [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "pcie_link_errors.py watch"; then sudo -n kill "$p"; fi
  rm -f "$D/watch.pid"; sleep 2; }
release() {
  {
  sudo -n /usr/bin/python3 "$D/powermizer.py" set adaptive
  [ -e "$D/watch.pid" ] || watch_start "$D/watch-lane.jsonl"
  sudo -n chattr -i "$C/NO-PAUSE" 2> /dev/null
  rm -f "$C/NO-PAUSE"
  echo "[$(ts)] released: pause file $([ -e "$C/NO-PAUSE" ] && echo STILL-THERE || echo removed)"
  } >> "$L" 2>&1
}
trap release EXIT
{
echo "[$(ts)] waiting for window.sh to finish"
until grep -q "DONE-window" "$D/window.log" 2> /dev/null; do sleep 10; done
for _ in $(seq 1 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${used:-9999}" -lt 1000 ] && break; sleep 5
done
if [ "${used:-9999}" -ge 1000 ]; then echo "[$(ts)] GPUs not free: test skipped"; exit 0; fi
watch_stop
sleep 20
state "adaptive, idle"
/usr/bin/python3 "$D/powermizer.py" get
echo "[$(ts)] == set prefer-maximum-performance"
if ! sudo -n /usr/bin/python3 "$D/powermizer.py" set max; then echo "[$(ts)] set failed: test skipped"; exit 0; fi
sleep 30
state "max performance, idle 30 s"
echo "[$(ts)] == idle and busy arms in max performance"
PYTHONNOUSERSITE=1 "$PY" scripts/bench/pcie_link_stress.py --seconds 20 --repeat 2 --arms idle,busy --json "$D/pm-maxperf.json"
echo "[$(ts)] stress rc=$?"
echo "[$(ts)] == root ports for 60 s, cards idle, max performance"
sudo -n python3 "$TOOL" speed --seconds 60 --json "$D/speed-maxperf-idle.json"
state "max performance, idle after the run"
echo "[$(ts)] == back to adaptive"
sudo -n /usr/bin/python3 "$D/powermizer.py" set adaptive
sleep 40
state "adaptive again, idle 40 s"
sudo -n python3 "$TOOL" speed --seconds 30 --json "$D/speed-adaptive-after.json"
state "adaptive again, end"
echo "[$(ts)] DONE-window2"
} >> "$L" 2>&1
