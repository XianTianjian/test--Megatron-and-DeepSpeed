# Megatron 与 DeepSpeed 双机训练说明

## 目标与机器

本仓库保存 Megatron-LM 与 DeepSpeed 在两台 A100 节点上的双机四卡训练源码、
配置和启动脚本。

| 节点 | 地址 | 主机名 | 角色 |
|---|---|---|---|
| 112 | `192.168.5.112` | `xfusion-2` | 协调节点、node rank 0 |
| 113 | `192.168.5.113` | `xfusion-3` | node rank 1 |

远程用户：

```text
xiajinyi25
```

远程工作目录：

```text
/home/xiajinyi25/Megatron_test
/home/xiajinyi25/DeepSpeed_test
```

每个节点使用 2 张 NVIDIA A100-PCIE-40GB，总 world size 为 4。通信接口为
`bond0`，RDMA 设备为 `mlx5_1`，GID index 为 3。

本地仓库：

```text
/Users/xiantianjian/test--Megatron-and-DeepSpeed
```

注意：部署时必须从本地分别同步到 112、113，不要先传到 112 再由 112 中转。
不要修改其他用户目录、进程或共享内存。

## 项目结构

```text
Megatron_test/
├── scripts/
│   ├── run.sh
│   ├── run_node.sh
│   ├── run_rank_local.sh
│   ├── run_megatron_ft.sh
│   └── run_megatron_xjy.sh
└── src/
    ├── Megatron-LM/
    └── apex/

DeepSpeed_test/
├── configs/ds_zero1.json
├── scripts/
│   ├── run.sh
│   └── run_node.sh
└── train_mock.py
```

- `scripts/run.sh`：只在 112 上执行的双机协调入口。
- `scripts/run_node.sh`：112、113 共用的节点 worker。
- `Megatron_test/scripts/run_rank_local.sh`：113 曾使用的独立版本，仅作保留，不是默认入口。
- `run_megatron_ft.sh`、`run_megatron_xjy.sh`：NCCL 容错实验入口，不属于基础训练脚本。
- `Megatron_test/src/Megatron-LM/` 和 `Megatron_test/src/apex/` 是上游源码快照。

修改 `Megatron_test/src/Megatron-LM/` 内部文件时，还必须遵守该目录自己的
`AGENTS.md`。

## 环境

Megatron：

```text
/home/xiajinyi25/Megatron_test/conda_env
PyTorch 2.11.0+cu128
Megatron Core 0.19.0
Transformer Engine 2.16.0
```

DeepSpeed：

```text
/home/xiajinyi25/DeepSpeed_test/env
PyTorch 2.11.0+cu128
DeepSpeed 0.19.2
```

CUDA 12.8 环境由下列脚本设置：

```text
/home/xiajinyi25/Megatron_test/scripts/cuda_12_8.sh
```

Conda、venv、训练数据、tokenizer、日志、缓存、编译产物和 `secrets/` 不进入 Git。

## 运行前资源检查

任何训练前必须同时检查 112、113：

```bash
for host in 192.168.5.112 192.168.5.113; do
    ssh xiajinyi25@${host} '
        hostname
        nvidia-smi \
          --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
          --format=csv,noheader,nounits
        nvidia-smi \
          --query-compute-apps=pid,process_name,used_memory \
          --format=csv,noheader,nounits
        free -h
        df -h /home
        ps -eo pid,user,etimes,command |
          grep -E "(torchrun|deepspeed|pretrain_gpt|train_mock)" |
          grep -v grep || true
    '
done
```

只要任一目标 GPU 存在其他用户进程或持续利用率，就不要启动双机训练。
不得终止、暂停或覆盖其他用户任务。

## Megatron 基础训练

当前基础配置：

| 参数 | 值 |
|---|---:|
| layers | 12 |
| hidden size | 512 |
| attention heads | 8 |
| sequence length | 1024 |
| micro batch | 4 |
| global batch | 16 |
| iterations | 20 |
| precision | BF16 |
| parallelism | DP=4 |

训练使用 mock data，但 Hugging Face tokenizer 文件仍来自远程：

```text
/home/xiajinyi25/Megatron_test/data/tokenizer/gpt2
```

从 112 启动：

```bash
cd /home/xiajinyi25/Megatron_test
bash scripts/run.sh
```

`--eval-interval` 和 `--eval-iters` 目前不能删除。Megatron 0.19.0 的
`get_train_valid_test_num_samples()` 会直接使用 `train_iters // eval_interval`；
缺少 `eval_interval` 会触发 `TypeError`。

## DeepSpeed 基础训练

`train_mock.py` 使用合成 token，不依赖外部数据集。默认配置：

| 参数 | 值 |
|---|---:|
| layers | 4 |
| hidden size | 512 |
| attention heads | 8 |
| sequence length | 1024 |
| micro batch | 4 |
| global batch | 16 |
| iterations | 20 |
| precision | BF16 |
| ZeRO stage | 1 |

从 112 启动：

```bash
cd /home/xiajinyi25/DeepSpeed_test
bash scripts/run.sh
```

双机四卡时必须满足：

```text
train_batch_size
= train_micro_batch_size_per_gpu × world_size × gradient_accumulation_steps
= 4 × 4 × 1
= 16
```

单机双卡 smoke test 使用临时配置时，应把 `train_batch_size` 改为 8；不要因此修改
正式双机配置。

## 脚本最小化原则

基础启动脚本只保留：

1. 项目与环境路径。
2. node rank、节点数、每节点进程数、master 地址和端口。
3. `bond0`、`mlx5_1`、GID index 3 等必要通信配置。
4. Megatron 必需的模型、batch、训练步数、精度、mock data 和 tokenizer 参数。
5. DeepSpeed 配置文件入口。

不要在 shell 脚本中重复 `train_mock.py` 已提供的默认参数。版本打印、环境诊断、
额外 `cd`、重复激活、装饰性输出和日志包装不放入最小启动脚本；需要诊断时从外层
命令临时添加。

故障注入和恢复脚本包含额外的 NCCL、插件、engine、CQE 注入及日志参数，不得按基础
训练脚本的规则盲目删除。

## 验证标准

修改脚本后先做静态检查：

```bash
cd /Users/xiantianjian/test--Megatron-and-DeepSpeed

bash -n \
  Megatron_test/scripts/run.sh \
  Megatron_test/scripts/run_node.sh \
  DeepSpeed_test/scripts/run.sh \
  DeepSpeed_test/scripts/run_node.sh

python3 -m py_compile DeepSpeed_test/train_mock.py
python3 -m json.tool DeepSpeed_test/configs/ds_zero1.json >/dev/null
```

训练验收要求：

| 检查项 | 要求 |
|---|---|
| 进程退出 | exit 0 |
| iteration | 达到配置的最后一轮 |
| loss | 有限值，无 NaN/Inf |
| skipped iterations | 0 |
| 分布式 | 所有 rank 正常结束 |
| 清理 | 无遗留训练进程和 GPU 显存占用 |

训练后再次运行资源检查。Megatron、DeepSpeed 的 warning 不能直接视为失败，但
`Traceback`、`ChildFailedError`、NCCL error、NaN 或非零退出码必须记录并定位。

## 部署

基础脚本的部署范围：

| 文件 | 112 | 113 |
|---|:---:|:---:|
| `Megatron_test/scripts/run.sh` | 同步 | 不同步 |
| `Megatron_test/scripts/run_node.sh` | 同步 | 同步 |
| `DeepSpeed_test/scripts/run.sh` | 同步 | 不同步 |
| `DeepSpeed_test/scripts/run_node.sh` | 同步 | 同步 |

同步后检查 Shell 语法和 SHA-256。两台机器的 `run_node.sh` 必须一致。

```bash
sha256sum \
  Megatron_test/scripts/run_node.sh \
  DeepSpeed_test/scripts/run_node.sh
```

不要把本地 `.git/`、环境、数据、日志、缓存或凭据同步到远程。优先依靠 Git 历史
保留源码版本，不在远程项目中批量创建备份目录。

## 清理与故障处理

训练异常退出后先只读检查：

```bash
for host in 192.168.5.112 192.168.5.113; do
    ssh xiajinyi25@${host} '
        pgrep -af \
          "/home/xiajinyi25/(Megatron_test|DeepSpeed_test).*(torchrun|pretrain_gpt.py|train_mock.py)" \
          || true
        nvidia-smi \
          --query-compute-apps=pid,process_name,used_memory \
          --format=csv,noheader,nounits
    '
done
```

确认 PID、用户和完整命令均属于本项目后，才能定向终止。禁止使用
`pkill python`、`killall python` 或按宽泛关键词清理。

## 当前验证状态

2026-07-27 在资源空闲的 113 上完成：

| 项目 | 拓扑 | 结果 |
|---|---|---|
| Megatron | 单机双卡，2 iterations | exit 0，训练及 validation/test 完成 |
| DeepSpeed | 单机双卡，20 iterations | exit 0，ZeRO-1 训练完成 |

验证结束后 113 两张 GPU 均恢复为 0 MiB，无遗留训练进程。该结果证明环境和基础
训练链可用，不等同于精简脚本后的完整双机四卡验证。完整双机测试必须等待 112、113
同时空闲后执行。

## Git 与修改边界

- 修改前检查 `git status --short --branch`，保留用户已有改动。
- 只提交源码、配置和文档，不提交运行时产物。
- 不提交真实密钥、token、账号密码或远程 `secrets/`。
- 上游 Megatron-LM 和 Apex 源码默认视为 vendored；没有明确需求时不要批量格式化。
- 基础训练修改不要顺带改动 NCCL-Warden、故障注入或恢复实验脚本。
- 所有结论区分静态检查、环境导入、单机 smoke test 和完整双机运行。
