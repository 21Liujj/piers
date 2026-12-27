# 第六至八轮复算与运行说明

## 不租 GPU 也能复算的部分

在含有本次结果的本地 piers 目录运行下列命令。依赖 Python 3.11 及以上和 NumPy。脚本从逐图计数、混淆矩阵、选择清单和分次测速记录重算主要点估计。置信区间由各评分入口生成。复算不等同于重新训练。

```bash
python scripts/paper/verify_thesis.py
```

结果位于 results/thesis_20261227。Git 仓库收录统计、逐图计数和协议，训练权重与原始数据另行管理。

| 位置 | 内容 |
|---|---|
| round6/original/audit_score.json | 本轮稠密基线和历史预测的汇总矩阵、差异像素数 |
| round6/joint/*/score | 三种子五结构校准与联合决策，图像或原图配对 |
| round6/vision/score、round7/syn/score | 三记忆、五候选的整图与接缝矩阵 |
| round7/adapt、round7/allocation、round7/cost | 监督与无监督分开、批内预算分配、单进程测速 |
| round8/masks、round8/memory、round8/seam | 互斥掩码、两种局部池化、另外 80 地点的反事实回放 |
| round8/matched、round8/budget | 同投影、同权重、同样本的稠密和稀疏读取量比较 |

## 完整运行环境

下文路径用于演示目录布局。先在独立副本中准备历史数据和冻结的基准输出。

本地代码基于 GitHub main 的 b3fb9af，叠加研究版语义引擎、历史读量跟踪及必要依赖。独立复现实验仍需历史项目的数据目录、各轮冻结候选和外部权重。特别是 runs/round3、runs/round4/transfer、runs/round5、runs/study-transfer、同级 piers-main/runs 中的源域校准及 DensePASS 索引，和同级 data 中的验证图像及标签。没有重新跑 Grounding DINO 和所有历史文本候选。代码内的本机绝对路径应随数据根目录一起迁移。

实验虚拟环境复用基础镜像的 PyTorch。实际版本为 Python 3.12.3、PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128、NumPy 2.2.6、OpenCV headless 4.12.0.88、Pillow 11.3.0、SciPy 1.18.1、Hydra 1.3.8、iopath 0.1.10、timm 1.0.32。旧环境和硬件并非逐位一致。本轮复算的 DensePASS100 稠密基线为 60.295261%，旧归档 60.296067%，81,920,000 个输出像素中 7,395 个不同。本轮稠密基线使用两种投影方式的最终类别图完全相同。该检查没有分离驱动、数值精度和库版本的贡献。

## 从旧五轮底座重做

以下命令用于只包含旧五轮的独立副本。多个入口按设计拒绝覆盖已有结果，请勿在保存正式结果的目录直接重跑。训练和预测分开，所有校准、预算与消融都应在评分前冻结。推理和测速不要并发。正式实验的代码与数据清单哈希保存在各自协议中。

```bash
set -e
cd /root/autodl-tmp/piers-research
export PATH=/root/autodl-tmp/piers-v6/bin:$PATH
export PYTHONPATH="$PWD/src:$PWD/scripts/paper:$PWD/scripts/piers:$PWD/experiments/paper20261109/runtime"
export PIERS_WEIGHTS_ROOT=/root/autodl-tmp/weights
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=scripts/paper
python "$p/study_inference.py" --variants original --workers 8 --out runs/round6/original
python "$p/round6_replay_check.py"
python "$p/round6_joint.py" prepare
for seed in 1234 2345 3456
do
    python "$p/round6_joint.py" train --seed "$seed"
done
for profile in source dense sparse wild
do
    python "$p/round6_joint.py" predict --profile "$profile"
    python "$p/round6_joint_score.py" "$profile"
done
python "$p/round6_vision.py" --workers 8 --out runs/round6/vision
python "$p/round6_vision_score.py" --run runs/round6/vision
python "$p/round7_syn.py" manifest --out runs/round7/syn_manifest
python "$p/round7_syn.py" infer --manifest runs/round7/syn_manifest --out runs/round7/syn --workers 8
python "$p/round7_syn_score.py" --run runs/round7/syn --workers 6
python "$p/round7_allocation.py"
python "$p/round7_cost.py"
python "$p/round7_adapt.py" train
for profile in dense sparse wild
do
    python "$p/round7_adapt.py" predict --profile "$profile"
    python "$p/round7_adapt.py" score --profile "$profile"
done
python "$p/round8_seam.py" infer --workers 7
python "$p/round8_seam.py" score
python "$p/round8_memory.py" --workers 8 --out runs/round8/memory
python "$p/round8_memory_score.py" --run runs/round8/memory
python "$p/round8_masks.py" predict
python "$p/round8_masks.py" score
python "$p/round8_matched.py" predict
python "$p/round8_matched.py" score
python "$p/round8_budget.py" infer
python "$p/round8_budget.py" score
python "$p/verify_thesis.py" runs
```

每个程序只针对对应的输入和评测口径，不能用实验用时直接推断系统吞吐。round7_cost 单独串行运行。采用文件哈希、图像 ID 及配对稽核有助于复算，但历史数据曾经被查看，仍应将本轮称为开发验证和跨域复验。
