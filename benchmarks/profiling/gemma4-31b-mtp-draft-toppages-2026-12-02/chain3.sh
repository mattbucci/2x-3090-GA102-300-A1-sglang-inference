#!/bin/bash
# After chain2: (1) plain arm (SPEC_DECODE=0), (2) the off arm on the PRISTINE tree (backups restored for one boot,
# then the patched files put back and verified). Proves "switch off == the tree before the change".
R=/home/letsrtfm/AI/2x-3090-GA102-300-A1-sglang-inference/benchmarks/profiling/gemma4-31b-mtp-draft-toppages-2026-12-02
T=/data/sglang-rebase-v0523; L=$R/chain.log; P=/var/tmp/mtp-toppages-1202/patched
FILES="python/sglang/srt/layers/attention/triton_backend.py python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py"
until grep -q "DONE2 (" $L; do sleep 15; done
sleep 5
bash $R/chain.sh plain
pgrep -f "[s]glang.launch_server" >/dev/null && { echo "[$(date +%T)] chain3 ABORT: a server is running, tree not touched" >> $L; exit 1; }
mkdir -p $P
for f in $FILES; do mkdir -p $P/$(dirname $f); cp -p $T/$f $P/$f || exit 1; done
restore() { for f in $FILES; do cp -p $P/$f $T/$f; done
  for f in $FILES; do cmp -s $P/$f $T/$f || echo "[$(date +%T)] chain3 ERROR: $f not restored" >> $L; done
  echo "[$(date +%T)] chain3: patched files back in the tree: $(cd $T && sha256sum $FILES | cut -c1-12 | tr '\n' ' ')" >> $L; }
trap restore EXIT
for f in $FILES; do cp -p $R/tree-backups/$f $T/$f; done
echo "[$(date +%T)] chain3: tree files = backups for the pristine arm: $(cd $T && sha256sum $FILES | cut -c1-12 | tr '\n' ' ')" >> $L
bash $R/chain.sh pristine
