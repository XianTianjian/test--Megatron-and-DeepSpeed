#!/usr/bin/env bash
# DeepSpeed two-node mock training launcher. Run from xfusion-2:
#   cd /home/xiajinyi25/DeepSpeed_test && bash scripts/run.sh
set -euo pipefail
ROOT=/home/xiajinyi25/DeepSpeed_test

echo "=== Launching DeepSpeed xfusion-2(rank 0) + xfusion-3(rank 1) ==="
ssh xfusion-2 "cd $ROOT && bash scripts/run_node.sh 0" &
P2=$!
sleep 2
ssh xfusion-3 "cd $ROOT && bash scripts/run_node.sh 1" &
P3=$!
wait $P2 $P3
echo "=== Done ==="
