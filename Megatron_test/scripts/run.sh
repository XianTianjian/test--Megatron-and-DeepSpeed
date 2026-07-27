#!/usr/bin/env bash
# Megatron-LM 2-node 4-GPU — single-command launch from xfusion-2
set -euo pipefail
ROOT=/home/xiajinyi25/Megatron_test
echo "=== Launching xfusion-2 (rank 0) + xfusion-3 (rank 1) ==="
ssh xfusion-2 "cd $ROOT && bash scripts/run_node.sh 0" &
P2=$!
sleep 2
ssh xfusion-3 "cd $ROOT && bash scripts/run_node.sh 1" &
P3=$!
wait $P2 $P3
echo "=== Done ==="
