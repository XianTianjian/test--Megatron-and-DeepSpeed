#!/usr/bin/env bash
set -euo pipefail

ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
NODE_RANK="${1:-0}"

source "$ROOT/scripts/cuda_12_8.sh"
export LD_LIBRARY_PATH="$CUDA_HOME/lib"
export NCCL_SOCKET_IFNAME=bond0 NCCL_IB_HCA=mlx5_1 NCCL_IB_GID_INDEX=3 GLOO_SOCKET_IFNAME=bond0

exec "$ROOT/conda_env/bin/torchrun" \
    --nproc_per_node 2 --nnodes 2 --node_rank "$NODE_RANK" \
    --master_addr xfusion-2 --master_port 29501 \
    "$ROOT/src/Megatron-LM/pretrain_gpt.py" \
    --transformer-impl local \
    --num-layers 12 --hidden-size 512 --num-attention-heads 8 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 4 --global-batch-size 16 \
    --train-iters 20 --lr 3.0e-4 \
    --eval-interval 5 --eval-iters 2 \
    --bf16 --mock-data \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$ROOT/data/tokenizer/gpt2"
