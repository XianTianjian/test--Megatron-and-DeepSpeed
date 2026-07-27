#!/usr/bin/env bash
# Megatron + NCCL-Warden (dev/xjy) — smoke for bugs before merging ymy fixes.
# Usage:
#   bash run_megatron_xjy.sh native   # stock NCCL IB (no plugin/engine)
#   bash run_megatron_xjy.sh steady   # plugin+engine, no CQFI
#   bash run_megatron_xjy.sh inject   # CQFI flush → long-term relay
#   bash run_megatron_xjy.sh --worker <mode> <node_rank> <run_id> <port>
set -u

MEGA=/home/xiajinyi25/Megatron_test
WARDEN=/home/xiajinyi25/ymy/NCCL-Warden
SCRIPT="$MEGA/scripts/run_megatron_xjy.sh"
MASTER_ADDR="${MASTER_ADDR:-xfusion-2}"
MASTER_PORT="${MASTER_PORT:-29651}"
ITERS="${ITERS:-20}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
NCCL_LIB="$WARDEN/build/nccl/lib"
PLUGIN="$WARDEN/build/plugin/libnccl-net-ft.so"
CQFI="$WARDEN/build/fault-inject/libcqfi.so"
ENGINE="$WARDEN/build/engine/ft_engine"
UDS_PATH="/tmp/nccl-warden.sock"

usage() { echo "Usage: bash $SCRIPT {native|steady|inject}"; }

sync_bins() {
  echo "Syncing xjy binaries to 192.168.5.113 ..."
  ssh -o BatchMode=yes 192.168.5.113 "mkdir -p $WARDEN/build/plugin $WARDEN/build/engine $WARDEN/build/fault-inject $WARDEN/build/nccl/lib"
  scp -q "$ENGINE" "192.168.5.113:$ENGINE"
  scp -q "$PLUGIN" "192.168.5.113:$PLUGIN"
  scp -q "$CQFI" "192.168.5.113:$CQFI"
  # Resolve NCCL soname chain on remote
  local real base
  real=$(readlink -f "$NCCL_LIB/libnccl.so")
  base=$(basename "$real")
  scp -q "$real" "192.168.5.113:$NCCL_LIB/$base"
  ssh -o BatchMode=yes 192.168.5.113 \
    "cd $NCCL_LIB && ln -sfn $base libnccl.so.2 && ln -sfn libnccl.so.2 libnccl.so"
  echo "Binary sync done"
}

restart_engines() {
  pkill -9 -x ft_engine 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 'pkill -9 -x ft_engine 2>/dev/null || true' 2>/dev/null || true
  pkill -9 -x all_reduce_perf 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 'pkill -9 -x all_reduce_perf 2>/dev/null || true' 2>/dev/null || true
  sleep 2
  rm -f "$UDS_PATH" /tmp/ft_engine.sock /dev/shm/ft_engine_shm
  # Avoid accidental glob expansion of unrelated /dev/shm/nccl-* files
  rm -f /dev/shm/nccl-warden /dev/shm/nccl-warden.* 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 \
    "rm -f $UDS_PATH /tmp/ft_engine.sock /dev/shm/ft_engine_shm /dev/shm/nccl-warden /dev/shm/nccl-warden.*" 2>/dev/null || true
  # xjy engine: argv[1] = UDS path
  nohup "$ENGINE" "$UDS_PATH" >/tmp/ft_engine_112.log 2>&1 < /dev/null &
  disown "$!" 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 \
    "nohup '$ENGINE' '$UDS_PATH' >/tmp/ft_engine_113.log 2>&1 < /dev/null & sleep 2"
  sleep 2
  if [[ ! -S "$UDS_PATH" ]]; then
    echo "ENGINE sock missing on 112 ($UDS_PATH)" >&2
    tail -30 /tmp/ft_engine_112.log >&2 || true
    return 1
  fi
  if ! ssh -o BatchMode=yes 192.168.5.113 "test -S $UDS_PATH"; then
    echo "ENGINE sock missing on 113" >&2
    ssh -o BatchMode=yes 192.168.5.113 "tail -30 /tmp/ft_engine_113.log" >&2 || true
    return 1
  fi
  echo "engines up: $(pgrep -a ft_engine | tr '\n' '|')"
}

run_worker() {
  local mode="$1" node_rank="$2" run_id="$3" master_port="$4"
  local logdir="$MEGA/logs/megatron_xjy_${mode}_${run_id}"
  mkdir -p "$logdir"
  exec > >(tee "$logdir/train.node${node_rank}.log") 2>&1

  source /home/xiajinyi25/miniforge3/etc/profile.d/conda.sh
  # conda cuda-nvcc activate scripts require these under `set -u`
  export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS-}"
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS-}"
  conda activate "$MEGA/conda_env"
  source "$MEGA/scripts/cuda_12_8.sh"

  export LD_LIBRARY_PATH="$NCCL_LIB:$WARDEN/build/plugin:$WARDEN/build/fault-inject:${LD_LIBRARY_PATH:-}"
  # Force our NCCL over torch's bundled one. Preload libnccl LAST so plugin/cqfi
  # ibv wrappers initialise first (preloading libnccl first broke the plugin's
  # ibv_open_device when CQFI was loaded — devices failed to open).
  export LD_PRELOAD="$NCCL_LIB/libnccl.so"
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
  unset NCCL_PROTO NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_CQFI_ENABLE NCCL_NET_PLUGIN NCCL_WARDEN_ENABLE

  if [[ "$mode" == "native" ]]; then
    # Stock NCCL built-in NET/IB — no Warden plugin/engine.
    :
  elif [[ "$mode" == "steady" ]]; then
    export NCCL_NET_PLUGIN="$PLUGIN"
    export NCCL_WARDEN_ENABLE=1
  elif [[ "$mode" == "inject" ]]; then
    # Match xjy unit test: plugin before cqfi; libnccl last.
    export LD_PRELOAD="$PLUGIN:$CQFI:$NCCL_LIB/libnccl.so"
    export NCCL_NET_PLUGIN="$PLUGIN"
    export NCCL_WARDEN_ENABLE=1
    export NCCL_CQFI_ENABLE=1
    # Megatron init has many RDMA_WRITE CQEs; ON=50 often hits before Engine UDS
    # is stable → ipcSend Broken pipe → abort(). Delay past init (unit test AR
    # still uses 50). Override with NCCL_CQFI_ON if needed.
    export NCCL_CQFI_ON="${NCCL_CQFI_ON:-500}"
    export NCCL_CQFI_STATUS="${NCCL_CQFI_STATUS:-flush}"
    export NCCL_CQFI_OPCODE="${NCCL_CQFI_OPCODE:-RDMA_WRITE}"
    export NCCL_CQFI_VERBOSE=1
    export NCCL_P2P_DISABLE=1
    export NCCL_SHM_DISABLE=1
    export NCCL_PROTO=Simple
  fi

  echo "=== Megatron xjy worker mode=$mode rank=$node_rank ==="
  echo "LD_PRELOAD=$LD_PRELOAD"
  echo "NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-unset}"
  echo "NCCL_WARDEN_ENABLE=${NCCL_WARDEN_ENABLE:-unset}"
  echo "NCCL_CQFI_ENABLE=${NCCL_CQFI_ENABLE:-unset} ON=${NCCL_CQFI_ON:-} STATUS=${NCCL_CQFI_STATUS:-}"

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
    --train-iters "${ITERS}" \
    --lr 3.0e-4 --min-lr 3.0e-5 --lr-decay-style cosine --lr-warmup-iters 5 \
    --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 \
    --bf16 --log-interval 1 --log-throughput \
    --eval-interval "${EVAL_INTERVAL}" --eval-iters 1 \
    --mock-data \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model "$MEGA/data/tokenizer/gpt2"
}

if [[ "${1:-}" == "--worker" ]]; then
  run_worker "$2" "$3" "$4" "$5"
  exit $?
fi

mode="${1:-}"
[[ "$mode" == "native" || "$mode" == "steady" || "$mode" == "inject" ]] || { usage; exit 2; }
[[ "$(hostname -s)" == "xfusion-2" ]] || { echo "run on xfusion-2"; exit 1; }

chmod +x "$SCRIPT" 2>/dev/null || true
scp -q "$SCRIPT" "192.168.5.113:$SCRIPT"
sync_bins
if [[ "$mode" == "native" ]]; then
  # No engine needed; kill leftovers so they don't hold IB/GPU.
  pkill -9 -x ft_engine 2>/dev/null || true
  ssh -o BatchMode=yes 192.168.5.113 'pkill -9 -x ft_engine 2>/dev/null || true' 2>/dev/null || true
  sleep 1
else
  restart_engines || exit 1
fi

run_id="$(date +%Y%m%d_%H%M%S)"
port=$MASTER_PORT
[[ "$mode" == "inject" ]] && port=$((MASTER_PORT + 1))
[[ "$mode" == "native" ]] && port=$((MASTER_PORT + 2))
logdir="$MEGA/logs/megatron_xjy_${mode}_${run_id}"
mkdir -p "$logdir"
echo "Starting Megatron xjy mode=$mode run_id=$run_id port=$port"
echo "Logs: $logdir"

ssh xfusion-2 "ITERS='$ITERS' EVAL_INTERVAL='$EVAL_INTERVAL' NCCL_CQFI_ON='${NCCL_CQFI_ON:-}' NCCL_CQFI_STATUS='${NCCL_CQFI_STATUS:-}' bash '$SCRIPT' --worker '$mode' 0 '$run_id' '$port'" &
p0=$!
sleep 3
ssh xfusion-3 "ITERS='$ITERS' EVAL_INTERVAL='$EVAL_INTERVAL' NCCL_CQFI_ON='${NCCL_CQFI_ON:-}' NCCL_CQFI_STATUS='${NCCL_CQFI_STATUS:-}' bash '$SCRIPT' --worker '$mode' 1 '$run_id' '$port'" &
p1=$!

set +e
wait "$p0"; s0=$?
wait "$p1"; s1=$?
set -e

scp -q "192.168.5.113:$logdir/train.node1.log" "$logdir/" 2>/dev/null || true
scp -q "192.168.5.113:$logdir/nccl.*" "$logdir/" 2>/dev/null || true
cp /tmp/ft_engine_112.log "$logdir/engine.node0.log" 2>/dev/null || true
scp -q 192.168.5.113:/tmp/ft_engine_113.log "$logdir/engine.node1.log" 2>/dev/null || true

{
  echo "mode=$mode s0=$s0 s1=$s1"
  head -5 "$logdir/train.node0.log" 2>/dev/null || true
  grep -E 'IB-FT|WARDEN|registered|via NET/IB|inject|QP_ERROR|Relay:|Traceback|Error|after training' \
    "$logdir/train.node0.log" "$logdir/engine.node0.log" 2>/dev/null | head -40 || true
} | tee "$logdir/summary.txt"

echo "Final status: node0=$s0 node1=$s1"
echo "Logs: $logdir"
exit $(( s0 != 0 || s1 != 0 ))
