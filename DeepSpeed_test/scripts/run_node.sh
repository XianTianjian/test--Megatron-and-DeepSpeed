#!/usr/bin/env bash
set -euo pipefail

DS_ROOT="${DEEPSPEED_TEST_DIR:-/home/xiajinyi25/DeepSpeed_test}"
MEGATRON_ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
DS_ENV="$DS_ROOT/env"
NODE_RANK="${1:-0}"

source "$MEGATRON_ROOT/scripts/cuda_12_8.sh"
export LD_LIBRARY_PATH="$CUDA_HOME/lib"
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_1 NCCL_IB_GID_INDEX=3 GLOO_SOCKET_IFNAME=bond0

exec "$DS_ENV/bin/python" -m torch.distributed.run \
    --nproc_per_node 2 --nnodes 2 --node_rank "$NODE_RANK" \
    --master_addr xfusion-2 --master_port 29601 \
    "$DS_ROOT/train_mock.py" \
    --deepspeed_config "$DS_ROOT/configs/ds_zero1.json"
