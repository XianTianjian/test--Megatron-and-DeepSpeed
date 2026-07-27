#!/usr/bin/env bash
set -euo pipefail

ROOT="${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}"
TRACE_LIB="${NCCL_TRACE_LIB:-/home/xiajinyi25/nccl_inject/nccl/build-trace/lib/libnccl.so.2.30.7}"
MASTER_ADDR="${MASTER_ADDR:-xfusion-2}"
MASTER_PORT="${MASTER_PORT:-29521}"
SCRIPT="$ROOT/scripts/run_nccl_net_trace.sh"

usage() {
  echo "Usage: bash $SCRIPT {dp4tp1pp1|dp1tp2pp2|dp2tp1pp2}"
  echo "  dp4tp1pp1: DP=4, TP=1, PP=1; data parallelism crosses nodes"
  echo "  dp1tp2pp2: DP=1, TP=2, PP=2; pipeline parallelism crosses nodes"
  echo "  dp2tp1pp2: DP=2, TP=1, PP=2; force DP+PP over NET via P2P/SHM disable"
}

run_worker() {
  local mode="$1"
  local node_rank="$2"
  local run_id="$3"
  local master_port="$4"
  local logdir="$ROOT/logs/nccl_net_${mode}_${run_id}"

  mkdir -p "$logdir"
  exec > >(tee "$logdir/train.node${node_rank}.log") 2>&1

  source /home/xiajinyi25/miniforge3/etc/profile.d/conda.sh
  # conda cuda-nvcc activate.d touches NVCC_PREPEND_FLAGS under set -u
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS-}"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS-}"
  conda activate "$ROOT/conda_env"
  source "$ROOT/scripts/cuda_12_8.sh"

  test -f "$TRACE_LIB" || {
    echo "TRACE-enabled NCCL library not found: $TRACE_LIB" >&2
    exit 1
  }

  export LD_PRELOAD="$TRACE_LIB"
  export NCCL_DEBUG=TRACE
  export NCCL_DEBUG_SUBSYS=NET
  export NCCL_DEBUG_FILE="$logdir/nccl.%h.%p.log"
  export NCCL_NET_SHARED_COMMS=1
  export NCCL_SOCKET_IFNAME=bond0
  export NCCL_IB_HCA=mlx5_1
  export NCCL_IB_GID_INDEX=3
  export GLOO_SOCKET_IFNAME=bond0
  export PYTHONPATH="$ROOT/src/Megatron-LM"
  unset NCCL_PROTO

  local parallel_args=()
  case "$mode" in
    dp4tp1pp1)
      parallel_args=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 1
      )
      ;;
    dp1tp2pp2)
      export CUDA_DEVICE_MAX_CONNECTIONS=1
      parallel_args=(
        --tensor-model-parallel-size 2
        --pipeline-model-parallel-size 2
      )
      ;;
    dp2tp1pp2)
      # Force both DP and PP traffic onto NET (disable CUDA P2P + SHM transports).
      # Confirmed NCCL env names: NCCL_P2P_DISABLE, NCCL_SHM_DISABLE.
      export NCCL_P2P_DISABLE=1
      export NCCL_SHM_DISABLE=1
      parallel_args=(
        --tensor-model-parallel-size 1
        --pipeline-model-parallel-size 2
      )
      ;;
    *)
      usage
      exit 2
      ;;
  esac

  cd "$ROOT"
  exec "$ROOT/conda_env/bin/torchrun" \
    --nproc_per_node 2 \
    --nnodes 2 \
    --node_rank "$node_rank" \
    --master_addr "$MASTER_ADDR" \
    --master_port "$master_port" \
    "$ROOT/src/Megatron-LM/pretrain_gpt.py" \
    --transformer-impl local \
    "${parallel_args[@]}" \
    --num-layers 12 \
    --hidden-size 512 \
    --num-attention-heads 8 \
    --seq-length 1024 \
    --max-position-embeddings 1024 \
    --micro-batch-size 4 \
    --global-batch-size 16 \
    --train-iters 20 \
    --lr 3.0e-4 \
    --min-lr 3.0e-5 \
    --lr-decay-style cosine \
    --lr-warmup-iters 5 \
    --weight-decay 0.1 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --clip-grad 1.0 \
    --bf16 \
    --log-interval 1 \
    --eval-interval 5 \
    --eval-iters 2 \
    --mock-data \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$ROOT/data/tokenizer/gpt2"
}

if [[ "${1:-}" == "--worker" ]]; then
  [[ $# -eq 5 ]] || {
    usage
    exit 2
  }
  run_worker "$2" "$3" "$4" "$5"
  exit $?
fi

[[ $# -eq 1 ]] || {
  usage
  exit 2
}
mode="$1"
[[ "$mode" == "dp4tp1pp1" || "$mode" == "dp1tp2pp2" || "$mode" == "dp2tp1pp2" ]] || {
  usage
  exit 2
}

if [[ "$(hostname -s)" != "xfusion-2" ]]; then
  echo "Run the orchestrator on xfusion-2." >&2
  exit 1
fi

for host in xfusion-2 xfusion-3; do
  echo "===== preflight: $host ====="
  ssh "$host" '
    who || true
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -q .; then
      echo "GPU is occupied" >&2
      exit 1
    fi
    if pgrep -af "[t]orchrun|[p]retrain_gpt.py"; then
      echo "Megatron process already exists" >&2
      exit 1
    fi
    rdma link show 2>/dev/null | grep -q "mlx5_1/1 state ACTIVE" || {
      echo "mlx5_1 is not ACTIVE" >&2
      exit 1
    }
  '
  ssh "$host" "test -x '$SCRIPT'"
done

run_id="$(date +%Y%m%d_%H%M%S)"
echo "Starting Megatron $mode trace run: $run_id"

ssh xfusion-2 "bash '$SCRIPT' --worker '$mode' 0 '$run_id' '$MASTER_PORT'" &
p0=$!
sleep 2
ssh xfusion-3 "bash '$SCRIPT' --worker '$mode' 1 '$run_id' '$MASTER_PORT'" &
p1=$!

set +e
wait "$p0"
s0=$?
wait "$p1"
s1=$?
set -e

echo "Final status: node0=$s0 node1=$s1"
echo "Logs: $ROOT/logs/nccl_net_${mode}_${run_id}/"
[[ "$s0" -eq 0 && "$s1" -eq 0 ]]
