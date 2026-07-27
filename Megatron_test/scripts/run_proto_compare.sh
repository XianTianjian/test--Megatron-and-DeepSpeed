#!/usr/bin/env bash
# Compare Megatron default proto vs NCCL_PROTO=Simple (no TRACE, no P2P/SHM disable).
# Modes: dp1tp2pp2 (cross-node PP) — where LL on NET was previously observed.
set -u

ROOT=/home/xiajinyi25/Megatron_test
SCRIPT="$ROOT/scripts/run_proto_compare.sh"
MASTER_ADDR="${MASTER_ADDR:-xfusion-2}"
MASTER_PORT="${MASTER_PORT:-29541}"
ITERS="${ITERS:-40}"

usage() { echo "Usage: bash $SCRIPT {default|simple}  OR  orchestrator: bash $SCRIPT compare"; }

run_worker() {
  local proto_mode="$1" node_rank="$2" run_id="$3" master_port="$4"
  local logdir="$ROOT/logs/proto_cmp_${proto_mode}_${run_id}"
  mkdir -p "$logdir"
  exec > >(tee "$logdir/train.node${node_rank}.log") 2>&1

  source /home/xiajinyi25/miniforge3/etc/profile.d/conda.sh
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS-}"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS-}"
  conda activate "$ROOT/conda_env"
  source "$ROOT/scripts/cuda_12_8.sh"

  export NCCL_SOCKET_IFNAME=bond0
  export NCCL_IB_HCA=mlx5_1
  export NCCL_IB_GID_INDEX=3
  export GLOO_SOCKET_IFNAME=bond0
  export PYTHONPATH="$ROOT/src/Megatron-LM"
  export CUDA_DEVICE_MAX_CONNECTIONS=1
  unset NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE
  unset LD_PRELOAD NCCL_NET_PLUGIN
  if [[ "$proto_mode" == "simple" ]]; then
    export NCCL_PROTO=Simple
  else
    unset NCCL_PROTO
  fi

  cd "$ROOT"
  exec "$ROOT/conda_env/bin/torchrun" \
    --nproc_per_node 2 --nnodes 2 --node_rank "$node_rank" \
    --master_addr "$MASTER_ADDR" --master_port "$master_port" \
    "$ROOT/src/Megatron-LM/pretrain_gpt.py" \
    --transformer-impl local \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --num-layers 12 --hidden-size 512 --num-attention-heads 8 \
    --seq-length 1024 --max-position-embeddings 1024 \
    --micro-batch-size 4 --global-batch-size 16 \
    --train-iters "$ITERS" \
    --lr 3.0e-4 --min-lr 3.0e-5 --lr-decay-style cosine --lr-warmup-iters 5 \
    --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 \
    --bf16 --log-interval 1 --eval-interval 100000 --eval-iters 0 \
    --mock-data \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$ROOT/data/tokenizer/gpt2"
}

if [[ "${1:-}" == "--worker" ]]; then
  run_worker "$2" "$3" "$4" "$5"
  exit $?
fi

[[ "${1:-}" == "compare" ]] || { usage; exit 2; }
[[ "$(hostname -s)" == "xfusion-2" ]] || { echo "run on xfusion-2"; exit 1; }

# sync self to remote
scp -q "$SCRIPT" "192.168.5.113:$SCRIPT"

summarize() {
  local tag="$1" log="$2"
  echo "===== $tag ====="
  grep -E 'data-parallel size|pipeline-model-parallel|NCCL_PROTO|iteration +'"$ITERS" "$log" | head -5 || true
  # avg iter time excluding first 5 (warmup) and eval lines
  awk -v iters="$ITERS" '
    /elapsed time per iteration \(ms\):/ {
      if (match($0, /iteration[[:space:]]+([0-9]+)/, a) && match($0, /elapsed time per iteration \(ms\):[[:space:]]+([0-9.]+)/, b)) {
        it=a[1]+0; t=b[1]+0;
        if (it >= 6 && it <= iters) { s+=t; n++ }
        if (it == 1) t1=t
        if (it == iters) tlast=t
      }
    }
    END {
      if (n>0) printf "avg_iter_ms(iter6-%d)=%.2f  n=%d  iter1=%.1f  iter_last=%.1f\n", iters, s/n, n, t1, tlast
      else print "NO_ITER_TIMING"
    }
  ' "$log"
}

OUT=/tmp/megatron_proto_cmp
mkdir -p "$OUT"
: > "$OUT/summary.txt"

for mode in default simple; do
  run_id="$(date +%Y%m%d_%H%M%S)"
  if [[ "$mode" == "simple" ]]; then port=$((MASTER_PORT + 1)); else port=$MASTER_PORT; fi
  echo ">> starting mode=$mode run_id=$run_id port=$port"
  ssh xfusion-2 "bash '$SCRIPT' --worker '$mode' 0 '$run_id' '$port'" &
  p0=$!
  sleep 2
  ssh xfusion-3 "bash '$SCRIPT' --worker '$mode' 1 '$run_id' '$port'" &
  p1=$!
  wait "$p0"; s0=$?
  wait "$p1"; s1=$?
  logdir="$ROOT/logs/proto_cmp_${mode}_${run_id}"
  # remote may have written node1 locally
  scp -q "192.168.5.113:$logdir/train.node1.log" "$logdir/" 2>/dev/null || true
  echo "mode=$mode status node0=$s0 node1=$s1 logdir=$logdir" | tee -a "$OUT/summary.txt"
  summarize "$mode" "$logdir/train.node0.log" | tee -a "$OUT/summary.txt"
  echo | tee -a "$OUT/summary.txt"
  sleep 3
done

echo "DONE -> $OUT/summary.txt"
cat "$OUT/summary.txt"
