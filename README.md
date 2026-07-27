# Megatron and DeepSpeed two-node tests

This repository preserves the reproducible source, launch scripts, and
configuration for two-node Megatron-LM and DeepSpeed experiments on:

- `xfusion-2` (`192.168.5.112`, rank 0)
- `xfusion-3` (`192.168.5.113`, rank 1)

## Projects

### `Megatron_test/`

Two-node Megatron-LM training and NCCL diagnostic scripts. The repository
contains the Megatron-LM 0.19.0 source snapshot and the Apex source used by the
remote test environment.

The canonical `scripts/run.sh` is the xfusion-2 coordinator. The rank-local
variant formerly stored as `scripts/run.sh` on xfusion-3 is preserved as
`scripts/run_rank_local.sh`. The xfusion-3-only NCCL trace and protocol
comparison scripts are also included.

### `DeepSpeed_test/`

A synthetic TinyGPT-style, two-node DeepSpeed smoke test using ZeRO stage 1.
The recorded remote environment used DeepSpeed 0.19.2.

## Deliberately excluded

Runtime-specific or sensitive material is not versioned:

- Conda/virtual environments and package caches
- Training data and tokenizer files
- Logs and generated native build artifacts
- The remote `secrets/` directory
- Nested Git metadata from the vendored upstream source trees

See [`SOURCE_PROVENANCE.md`](SOURCE_PROVENANCE.md) for the import source and
host differences.
