# Megatron Test Environment

Self-contained working directory:

```text
/home/xiajinyi25/Megatron_test
```

No admin/system changes are made. This setup uses an existing conda/miniforge installation and creates a new environment inside this directory.

## Host mapping

```text
192.168.5.112 / xfusion-2 / 10.99.3.2 / 10.99.4.2 -> node_rank 0
192.168.5.113 / xfusion-3 / 10.99.3.3 / 10.99.4.3 -> node_rank 1
```

## Main commands

```bash
cd /home/xiajinyi25/Megatron_test
bash scripts/preflight.sh
bash scripts/setup_conda_env.sh
bash scripts/verify_conda_env.sh
```

Two-node distributed smoke test, run on both machines at about the same time:

```bash
cd /home/xiajinyi25/Megatron_test
bash scripts/run_dist_smoke.sh
```

The first distributed test uses the known-good single 100G RDMA rail:

```text
mlx5_1 / ens7f1np1 / 10.99.3.x
```
