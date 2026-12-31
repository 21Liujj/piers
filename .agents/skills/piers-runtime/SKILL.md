---
name: piers-runtime
description: 在 PIERS 北京主实验机或重庆备份机上定位 Python 环境、核对任务和磁盘、迁移数据及重放 GPU 推理时使用。
---

# 实验机与存储

[R53 运行说明](../../../docs/research/round53_reproduce.md)　保留 `runs/r53/indoor_20261231_095132/` 和 `runs/r53_setup/` 原档。公开计数用 CPU 复算即可。新实验使用全新工作副本，保留原有检查点和相对目录关系。

两机工作目录为 `/root/autodl-tmp/piers-research`，是文件副本。由授权会话提供连接信息。北京用相邻目录 `piers-v6/bin/python`，重庆用 `envs/piers/bin/python`。下列命令在北京工作目录执行。

```bash
df -h / . && nvidia-smi
export PATH="/root/autodl-tmp/piers-v6/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD/scripts/paper:$PWD/scripts/piers:$PWD/experiments/paper20261109/runtime:/root/autodl-tmp/piers18-lib"
export PIERS_WEIGHTS_ROOT=/root/autodl-tmp/weights
python -B scripts/paper/round18_i1_clip.py verify
```

- [复算与重放](../../../docs/research/round17_24.md)分开。`results/` 存公开摘要，`runs/` 存冻结输出，有些写入只允许新路径。先查队列与余量。只在推理时并行，计时独占 GPU。
- 北京 R13 室内缓存、重庆 R6–8 部分备份由原路径链接到各自系统盘 `/root/piers-cold/`。跨机迁移或重装前需要连同目标文件备份，核对摘要和链接。重庆没有全部新原始预测。
- 先核对备份与计算进程再按用户要求处理计费实例。关机、释放实例和删除数据是不同操作。
