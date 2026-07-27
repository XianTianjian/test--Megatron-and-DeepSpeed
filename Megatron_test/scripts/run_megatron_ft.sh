#!/usr/bin/env bash
# Megatron + NCCL-Warden FT plugin + engine
# Usage:
#   bash run_megatron_ft.sh steady       # clean (no inject), DP1 TP2 PP2
#   bash run_megatron_ft.sh inject       # soft inject (retransmit only)
#   bash run_megatron_ft.sh inject_late  # soft inject threshold=5000
#   bash run_megatron_ft.sh hard_relay   # permanent FAULTED + long-term relay
#   bash run_megatron_ft.sh --worker <mode> <node_rank> <run_id> <port>
set -u

MEGA=/home/xiajinyi25/Megatron_test
WARDEN=/home/xiajinyi25/ymy/NCCL-Warden
SCRIPT="$MEGA/scripts/run_megatron_ft.sh"
MASTER_ADDR="${MASTER_ADDR:-xfusion-2}"
MASTER_PORT="${MASTER_PORT:-29551}"
ITERS="${ITERS:-20}"
NCCL_LIB="$WARDEN/build/nccl/lib"
PLUGIN="$WARDEN/build/plugin/libnccl-net-ft.so"
ENGINE="$WARDEN/build/engine/ft_engine"

usage() {
  echo "Usage: bash $SCRIPT {steady|inject|inject_late|hard_relay}"
}

restart_engines() {
  # Match binary name only — avoid killing this script via pkill -f.
  pkill -9 -x ft_engine 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 'pkill -9 -x ft_engine 2>/dev/null || true' 2>/dev/null || true
  # also kill leftover nccl-tests if holding GPUs
  pkill -9 -x all_reduce_perf 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 'pkill -9 -x all_reduce_perf 2>/dev/null || true' 2>/dev/null || true
  sleep 2
  rm -f /tmp/ft_engine.sock /tmp/nccl-warden.sock
  # Drop stale SHM so FtRecvSlot in_use flags from killed runs cannot leak.
  rm -f /dev/shm/ft_engine_shm
  ssh -o BatchMode=yes 192.168.5.113 'rm -f /tmp/ft_engine.sock /tmp/nccl-warden.sock /dev/shm/ft_engine_shm' 2>/dev/null || true
  nohup "$ENGINE" >/tmp/ft_engine_112.log 2>&1 < /dev/null &
  ssh -o BatchMode=yes 192.168.5.113 \
    "rm -f /tmp/ft_engine.sock /tmp/nccl-warden.sock /dev/shm/ft_engine_shm; nohup $ENGINE >/tmp/ft_engine_113.log 2>&1 < /dev/null & sleep 3"
  sleep 3
  if [[ ! -S /tmp/ft_engine.sock && ! -S /tmp/nccl-warden.sock ]]; then
    echo "ENGINE sock missing on 112" >&2
    tail -20 /tmp/ft_engine_112.log >&2 || true
    return 1
  fi
  echo "engines up: $(pgrep -a ft_engine | tr '\n' ' ; ')"
}

run_worker() {
  local mode="$1" node_rank="$2" run_id="$3" master_port="$4"
  local logdir="$MEGA/logs/megatron_ft_${mode}_${run_id}"
  mkdir -p "$logdir"
  exec > >(tee "$logdir/train.node${node_rank}.log") 2>&1

  source /home/xiajinyi25/miniforge3/etc/profile.d/conda.sh
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS-}"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS-}"
  conda activate "$MEGA/conda_env"
  source "$MEGA/scripts/cuda_12_8.sh"

  export LD_LIBRARY_PATH="$NCCL_LIB:$WARDEN/build/plugin:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="$NCCL_LIB/libnccl.so"
  export NCCL_NET_PLUGIN="$PLUGIN"
  export NCCL_IB_HCA=mlx5_1
  export NCCL_SOCKET_IFNAME=bond0
  export NCCL_IB_GID_INDEX=3
  export NCCL_NET_GDR_LEVEL=SYS
  export NCCL_CUMEM_ENABLE=1
  export GLOO_SOCKET_IFNAME=bond0
  export PYTHONPATH="$MEGA/src/Megatron-LM"
  export CUDA_DEVICE_MAX_CONNECTIONS=1
  export NCCL_DEBUG=INFO
  export NCCL_DEBUG_SUBSYS=INIT,NET
  export NCCL_DEBUG_FILE="$logdir/nccl.%h.%p.log"
  unset NCCL_PROTO NCCL_P2P_DISABLE NCCL_SHM_DISABLE

  if [[ "$mode" == "inject" || "$mode" == "inject_late" || "$mode" == "hard_relay" ]]; then
    if [[ "$mode" == "inject_late" ]]; then
      export NCCL_FT_INJECT_THRESHOLD="${NCCL_FT_INJECT_THRESHOLD:-5000}"
    else
      export NCCL_FT_INJECT_THRESHOLD="${NCCL_FT_INJECT_THRESHOLD:-50}"
    fi
    # Force more traffic onto NET so inject/relay is actually exercised.
    export NCCL_P2P_DISABLE=1
    export NCCL_SHM_DISABLE=1
    if [[ "$mode" == "hard_relay" ]]; then
      export NCCL_FT_PERMANENT_FAULT=1
      # Early inject so long-term relay covers remaining training iters.
      export NCCL_FT_INJECT_THRESHOLD="${NCCL_FT_INJECT_THRESHOLD:-5}"
      export NCCL_FT_INJECT_HOST="${NCCL_FT_INJECT_HOST:-xfusion-2}"
    fi
  fi

  echo "=== Megatron FT worker mode=$mode rank=$node_rank ==="
  echo "LD_PRELOAD=$LD_PRELOAD"
  echo "NCCL_NET_PLUGIN=$NCCL_NET_PLUGIN"
  echo "NCCL_FT_INJECT_THRESHOLD=${NCCL_FT_INJECT_THRESHOLD:-unset}"
  echo "NCCL_FT_PERMANENT_FAULT=${NCCL_FT_PERMANENT_FAULT:-unset}"
  echo "NCCL_FT_INJECT_HOST=${NCCL_FT_INJECT_HOST:-unset}"
  echo "NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-unset}"

  cd "$MEGA"
  exec "$MEGA/conda_env/bin/torchrun" \
    --nproc_per_node 2 --nnodes 2 --node_rank "$node_rank" \
    --master_addr "$MASTER_ADDR" --master_port "$master_port" \
    "$MEGA/src/Megatron-LM/pretrain_gpt.py" \
    --transformer-impl local \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --num-layers 12 --hidden-size 512 --num-attention-heads 8 \
    --seq-length 1024 --max-position-embeddings 1024 \
    --micro-batch-size 4 --global-batch-size 16 \
    --train-iters "${ITERS:-20}" \
    --lr 3.0e-4 --min-lr 3.0e-5 --lr-decay-style cosine --lr-warmup-iters 5 \
    --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 \
    --bf16 --log-interval 1 --log-throughput \
    --eval-interval "${EVAL_INTERVAL:-1000}" --eval-iters 1 \
    --mock-data \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$MEGA/data/tokenizer/gpt2"
}

if [[ "${1:-}" == "--worker" ]]; then
  run_worker "$2" "$3" "$4" "$5"
  exit $?
fi

mode="${1:-}"
[[ "$mode" == "steady" || "$mode" == "inject" || "$mode" == "inject_late" || "$mode" == "hard_relay" ]] || { usage; exit 2; }
[[ "$(hostname -s)" == "xfusion-2" ]] || { echo "run on xfusion-2"; exit 1; }

scp -q "$SCRIPT" "192.168.5.113:$SCRIPT"
scp -q "$PLUGIN" "192.168.5.113:$PLUGIN"
scp -q "$ENGINE" "192.168.5.113:$ENGINE" 2>/dev/null || true

restart_engines || exit 1

run_id="$(date +%Y%m%d_%H%M%S)"
port=$MASTER_PORT
[[ "$mode" == "inject" ]] && port=$((MASTER_PORT + 1))
[[ "$mode" == "inject_late" ]] && port=$((MASTER_PORT + 2))
[[ "$mode" == "hard_relay" ]] && port=$((MASTER_PORT + 3))
logdir="$MEGA/logs/megatron_ft_${mode}_${run_id}"
mkdir -p "$logdir"
echo "Starting Megatron FT mode=$mode run_id=$run_id port=$port"
echo "Logs: $logdir"

ssh xfusion-2 "ITERS='${ITERS:-20}' EVAL_INTERVAL='${EVAL_INTERVAL:-1000}' NCCL_FT_INJECT_THRESHOLD='${NCCL_FT_INJECT_THRESHOLD:-}' NCCL_FT_PERMANENT_FAULT='${NCCL_FT_PERMANENT_FAULT:-}' NCCL_FT_INJECT_HOST='${NCCL_FT_INJECT_HOST:-}' bash '$SCRIPT' --worker '$mode' 0 '$run_id' '$port'" &
p0=$!
sleep 3
ssh xfusion-3 "ITERS='${ITERS:-20}' EVAL_INTERVAL='${EVAL_INTERVAL:-1000}' NCCL_FT_INJECT_THRESHOLD='${NCCL_FT_INJECT_THRESHOLD:-}' NCCL_FT_PERMANENT_FAULT='${NCCL_FT_PERMANENT_FAULT:-}' NCCL_FT_INJECT_HOST='${NCCL_FT_INJECT_HOST:-}' bash '$SCRIPT' --worker '$mode' 1 '$run_id' '$port'" &
p1=$!

set +e
wait "$p0"; s0=$?
wait "$p1"; s1=$?
set -e

scp -q "192.168.5.113:$logdir/train.node1.log" "$logdir/" 2>/dev/null || true
scp -q "192.168.5.113:$logdir/nccl.*" "$logdir/" 2>/dev/null || true
# Preserve engine logs alongside plugin logs for relay-path diagnosis.
cp /tmp/ft_engine_112.log "$logdir/engine.node0.log" 2>/dev/null || true
scp -q 192.168.5.113:/tmp/ft_engine_113.log "$logdir/engine.node1.log" 2>/dev/null || true

echo "Final status: node0=$s0 node1=$s1"
echo "Logs: $logdir"

# quick summary
{
  echo "mode=$mode s0=$s0 s1=$s1"
  grep -E 'NCCL version|NET/IB-FT|data-parallel size|iteration +'"$ITERS"'|Fault|relay|ERROR|Error|Traceback' \
    "$logdir/train.node0.log" 2>/dev/null | head -40 || true
  grep -E 'NET/IB-FT|via NET/IB-FT|registered with engine|fault|relay' \
    "$logdir"/nccl.*.log 2>/dev/null | head -30 || true
} | tee "$logdir/summary.txt"

[[ "$s0" -eq 0 && "$s1" -eq 0 ]]
