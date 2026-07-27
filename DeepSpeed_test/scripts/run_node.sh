#!/usr/bin/env bash
# DeepSpeed single-node worker. Usage: run_node.sh <node_rank>
set -euo pipefail

DS_ROOT="${DEEPSPEED_TEST_DIR:-/home/xiajinyi25/DeepSpeed_test}"
MEGATRON_ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
DS_ENV="$DS_ROOT/env"

# Reuse the same CUDA 12.8 runtime setup as Megatron_test, but keep Python packages in DeepSpeed_test/env.
# cuda_12_8.sh may define ROOT, so never use ROOT below this line.
source "$MEGATRON_ROOT/scripts/cuda_12_8.sh"
export LD_LIBRARY_PATH="$CUDA_HOME/lib"
source "$DS_ENV/bin/activate"
cd "$DS_ROOT"

NODE_RANK="${1:-0}"
MASTER_ADDR="${MASTER_ADDR:-xfusion-2}"
MASTER_PORT="${MASTER_PORT:-29601}"

export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_1
export NCCL_IB_GID_INDEX=3
export GLOO_SOCKET_IFNAME=bond0
export PYTHONPATH="$DS_ROOT:${PYTHONPATH:-}"

LOGDIR="$DS_ROOT/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

echo "=== DeepSpeed rank $NODE_RANK | master=${MASTER_ADDR}:${MASTER_PORT} ==="
echo "python=$DS_ENV/bin/python"
echo "train=$DS_ROOT/train_mock.py"
"$DS_ENV/bin/python" - <<'PY'
import torch, deepspeed
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())
print('deepspeed', deepspeed.__version__)
PY

exec "$DS_ENV/bin/python" -m torch.distributed.run \
    --nproc_per_node    2 \
    --nnodes            2 \
    --node_rank         "$NODE_RANK" \
    --master_addr       "$MASTER_ADDR" \
    --master_port       "$MASTER_PORT" \
    "$DS_ROOT/train_mock.py" \
    --deepspeed_config  "$DS_ROOT/configs/ds_zero1.json" \
    --train-iters       20 \
    --micro-batch-size  4 \
    --seq-length        1024 \
    --hidden-size       512 \
    --num-layers        4 \
    --num-heads         8 \
    2>&1 | tee "$LOGDIR/node${NODE_RANK}.log"
