#!/usr/bin/env bash
ROOT=${MEGATRON_TEST_DIR:-/home/xiajinyi25/Megatron_test}
export CUDA_HOME="$ROOT/conda_env"
export CUDA_PATH="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib"
