# DeepSpeed two-node smoke test

This directory contains a synthetic TinyGPT-style training test for two nodes
and four GPUs. It does not require an external dataset.

The remote runtime used:

- DeepSpeed 0.19.2
- Two nodes with two processes per node
- NCCL over `bond0` and `mlx5_1`
- ZeRO stage 1 with BF16

Run the coordinator from xfusion-2:

```bash
cd /home/xiajinyi25/DeepSpeed_test
bash scripts/run.sh
```

The virtual environment is intentionally not committed. Create or restore
`DeepSpeed_test/env` with compatible PyTorch, CUDA, and DeepSpeed packages
before running the scripts.
