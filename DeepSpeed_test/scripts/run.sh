#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/xiajinyi25/DeepSpeed_test

ssh xfusion-2 "bash $ROOT/scripts/run_node.sh 0" &
p0=$!
ssh xfusion-3 "bash $ROOT/scripts/run_node.sh 1" &
p1=$!
wait "$p0" "$p1"
