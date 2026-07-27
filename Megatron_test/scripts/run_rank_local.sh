#!/usr/bin/env bash
# Megatron-LM 2-node 4-GPU smoke test (345M GPT3)
# Preserved from xfusion-3's original scripts/run.sh during repository import.
# Usage:
#   Rank 0:  ssh 192.168.5.112 "cd ~/Megatron_test && bash scripts/run.sh 0"
#   Rank 1:  ssh 192.168.5.113 "cd ~/Megatron_test && bash scripts/run.sh 1"

set -euo pipefail

ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
cd "$ROOT"
source scripts/cuda_12_8.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib"

NODE_RANK="${1:-0}"
MASTER_ADDR="${MASTER_ADDR:-192.168.5.112}"
MASTER_PORT="${MASTER_PORT:-29501}"

export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_1
export NCCL_IB_GID_INDEX=3
export GLOO_SOCKET_IFNAME=bond0
export PYTHONPATH="$ROOT/src/Megatron-LM:${PYTHONPATH:-}"

LOGDIR="$ROOT/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

echo "=== Rank $NODE_RANK | master=$MASTER_ADDR:$MASTER_PORT ==="

exec "$ROOT/conda_env/bin/torchrun" \
    --nproc_per_node    2 \
    --nnodes            2 \
    --node_rank         "$NODE_RANK" \
    --master_addr       "$MASTER_ADDR" \
    --master_port       "$MASTER_PORT" \
    "$ROOT/src/Megatron-LM/pretrain_gpt.py" \
    --transformer-impl      local \
    --num-layers            12 \
    --hidden-size           512 \
    --num-attention-heads   8 \
    --seq-length            1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size      4 \
    --global-batch-size     16 \
    --train-iters           20 \
    --lr                    3.0e-4 \
    --min-lr                3.0e-5 \
    --lr-decay-style        cosine \
    --lr-warmup-iters       5 \
    --weight-decay          0.1 \
    --adam-beta1            0.9 \
    --adam-beta2            0.95 \
    --clip-grad             1.0 \
    --bf16 \
    --log-interval          1 \
    --eval-interval         5 \
    --eval-iters            2 \
    --mock-data \
    --tokenizer-type        HuggingFaceTokenizer \
    --tokenizer-model       "$ROOT/data/tokenizer/gpt2" \
    2>&1 | tee "$LOGDIR/node${NODE_RANK}.log"
