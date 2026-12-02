#!/bin/bash
# Every comparison quoted in the README, from the receipts in this folder.
cd "$(dirname "$0")"
g() { python3 compare_greedy.py "$1-greedy.json:$2" "$3-greedy.json:$4" | sed -E 's/; first difference.*//'; }
r() { python3 compare_rows.py "$1-rows.json:$2" "$3-rows.json:$4"; }
{
echo "### greedy chats, one at a time"
g team32-off serial.r1 team32-off serial.r2; g team32-off serial.r1 team32-off.r2 serial.r1
g team32-bs1 serial.r1 team32-bs1.r2 serial.r1; g team32-multi8 serial.r1 team32-multi8.r2 serial.r1
g team32-off serial.r1 team32-bs1 serial.r1; g team32-off serial.r1 team32-multi8 serial.r1
g team32-bs1 serial.r1 team32-multi8 serial.r1; g one-slot-off serial.r1 one-slot serial.r1
g one-slot serial.r1 team32-bs1 serial.r1; g one-slot-off serial.r1 team32-off serial.r1
echo "### greedy chats, 8 at once"
g team32-off concurrent.r1 team32-off concurrent.r2; g team32-off concurrent.r1 team32-off.r2 concurrent.r1
g team32-bs1 concurrent.r1 team32-bs1 concurrent.r2; g team32-bs1 concurrent.r1 team32-bs1.r2 concurrent.r1
g team32-multi8 concurrent.r1 team32-multi8 concurrent.r2; g team32-multi8 concurrent.r1 team32-multi8.r2 concurrent.r1
g team32-off concurrent.r1 team32-bs1 concurrent.r1; g team32-off concurrent.r2 team32-bs1 concurrent.r2
g team32-off concurrent.r1 team32-multi8 concurrent.r1; g team32-off concurrent.r2 team32-multi8 concurrent.r2
} | tee greedy-comparisons.txt
{
echo "### prefill rows, one request at a time"
r team32-off.r2 serial.r1 team32-off.r2 serial.r2; r team32-off serial.r1 team32-off.r2 serial.r1
r team32-off.r2 serial.r1 team32-off.r2 serial-rev.r1
r team32-bs1 serial.r1 team32-bs1.r2 serial.r1; r team32-bs1 serial.r1 team32-bs1 serial-rev.r1
r team32-multi8 serial.r1 team32-multi8.r2 serial.r1; r team32-multi8 serial.r1 team32-multi8 serial-rev.r1
r one-slot serial.r1 team32-bs1 serial.r1; r one-slot-off serial.r1 team32-off serial.r1
r one-slot-off serial.r1 one-slot serial.r1
r team32-off serial.r1 team32-bs1 serial.r1; r team32-off serial.r1 team32-multi8 serial.r1
r team32-bs1 serial.r1 team32-multi8 serial.r1
echo "### prefill rows, 8 texts in one call"
r team32-off serial.r1 team32-off batch.r1
r team32-off batch.r1 team32-off batch.r2; r team32-off batch.r1 team32-off.r2 batch.r1
r team32-bs1 batch.r1 team32-bs1 batch.r2; r team32-bs1 batch.r1 team32-bs1.r2 batch.r1
r team32-multi8 batch.r1 team32-multi8 batch.r2; r team32-multi8 batch.r1 team32-multi8.r2 batch.r1
r team32-off batch.r1 team32-bs1 batch.r1; r team32-off batch.r2 team32-bs1 batch.r2
r team32-off batch.r1 team32-multi8 batch.r1; r team32-off batch.r2 team32-multi8 batch.r2
r team32-off.r2 batch.r1 team32-multi8.r2 batch.r1
} | tee rows-comparisons.txt
{
echo "### exact-size cold extends: eager vs one-slot graph"
python3 bucket_exact_gate.py --compare team32-off-exact.json team32-bs1-exact.json
echo "### eager vs eight-slot graph"; python3 bucket_exact_gate.py --compare team32-off-exact.json team32-multi8-exact.json
echo "### one-slot graph vs eight-slot graph"; python3 bucket_exact_gate.py --compare team32-bs1-exact.json team32-multi8-exact.json
} > exact-comparisons.txt; tail -1 exact-comparisons.txt
