#!/usr/bin/env bash
# Megatron-LM single-node worker
# Usage:  run_node.sh <node_rank>

set -euo pipefail

ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
cd "$ROOT"
source scripts/cuda_12_8.sh
export LD_LIBRARY_PATH="$CUDA_HOME/lib"

NODE_RANK="${1:-0}"

export NCCL_SOCKET_IFNAME=bond0
export NCCL_IB_HCA=mlx5_1
export NCCL_IB_GID_INDEX=3
export GLOO_SOCKET_IFNAME=bond0
export PYTHONPATH="$ROOT/src/Megatron-LM:${PYTHONPATH:-}"

LOGDIR="$ROOT/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

echo "=== Rank $NODE_RANK | master=xfusion-2:29501 ==="

exec "$ROOT/conda_env/bin/torchrun" \
    --nproc_per_node    2 \
    --nnodes            2 \
    --node_rank         "$NODE_RANK" \
    --master_addr       xfusion-2 \
    --master_port       29501 \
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
