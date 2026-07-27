# Source provenance

Imported on 2026-07-27 from the following remote working directories:

- `xiajinyi25@192.168.5.112:/home/xiajinyi25/Megatron_test`
- `xiajinyi25@192.168.5.113:/home/xiajinyi25/Megatron_test`
- `xiajinyi25@192.168.5.112:/home/xiajinyi25/DeepSpeed_test`
- `xiajinyi25@192.168.5.113:/home/xiajinyi25/DeepSpeed_test`

## Canonical copy and merge policy

- xfusion-2 is the canonical source for common project files.
- The two hosts had matching Megatron-LM `package_info.py` content, reporting
  version 0.19.0.
- The nested Apex checkout was clean at commit `becbb77cea4c` on both hosts
  before its Git metadata was removed for this combined repository.
- The common DeepSpeed configuration, launch scripts, and `train_mock.py` had
  identical SHA-256 hashes on both hosts. The installed environment reported
  DeepSpeed 0.19.2.
- xfusion-3's rank-local Megatron `run.sh` is preserved as
  `scripts/run_rank_local.sh`.
- xfusion-3-only `run_nccl_net_trace.sh` and `run_proto_compare.sh` are
  included.

## Exclusions

The import excludes environments, caches, datasets, logs, credentials,
compiled native objects, Python bytecode, and all nested `.git` directories.
These artifacts are host-specific, generated, sensitive, or too large for a
source repository.
