# PIERS 第十轮复算与数据说明

在仓库根目录使用 Python 3.11、NumPy 2.x。逐图统计位于 [results/round10](../../results/round10)。这些命令复验公开统计、计数和模型，全部可以在 CPU 上执行。保留原文件的 LF 换行与 NPZ 字节。

~~~bash
python scripts/paper/round10_risk.py verify --source results/round9/i1 --out results/round10/risk
python scripts/paper/round10_presence.py verify
python scripts/paper/round10_curve.py verify
python scripts/paper/round10_memory_score.py results/round10/memory
python scripts/paper/round10_phase.py verify
python scripts/paper/round10_yaw_score.py verify
python scripts/paper/round10_seam.py verify --out results/round10/seam --r9 results/round9
python scripts/paper/round10_ring_score.py verify
python scripts/paper/round10_replica_score.py verify
~~~

| 目录 | 复算对象 | 需要注意 |
|---|---|---|
| risk | 以 80 张训练图校准的面积基线 | 评分时另用原标签核对过第九轮计数 |
| presence | 每折 60 张拟合、20 张校准、20 张留出的双头模型，含拟合系数及折外输出 | verify 从已冻结特征重新拟合，curve 是事后排序诊断 |
| memory | 4 个新增策略和历史稀疏、稠密策略 | 各稀疏策略均为每图 9,216 个 token，标签不参与选点 |
| phase | 每查询的 logit 跨度、总变差和最大权重键变化 | 离线检查界与分布摘要，不重算 Q、K |
| yaw | 同图平移半圈后逆变换的匹配混淆 | 只统计同一物理区域的差值 |
| seam | 86 个拟合地点的特征与两视图计数、三组排序清单 | 利用第九轮双视图预测回放，无需重新补看 |
| ring、replica | 全景、接缝、核心、内部、对侧的分组混淆 | 每组 3 种布局各 18 次前向，每种布局的两种融合方式共用预测 |

## 在完整数据副本重新执行

需先完成[第九轮准备](round9_reproduce.md)，沿用其中环境变量、研究版语义引擎和原始数据结构。当前工作目录为项目根目录。训练依赖未公开的原始图像、标签、第三方权重和历史预测。包含输入路径的记录为原运行环境描述。请使用独立副本以免覆盖旧结果。

~~~bash
set -eu
p=scripts/paper
python "$p/round10_risk.py" freeze --check-r3
python "$p/round10_risk.py" score --check-gt
python "$p/round10_memory.py" infer --workers 8
python "$p/round10_memory.py" score
python "$p/round10_phase.py" run --workers 4
python "$p/round10_yaw.py" --workers 8
python "$p/round10_yaw_score.py" score
for stage in fit predict score verify
do
    python "$p/round10_seam.py" "$stage" --workers 6
done
python "$p/round10_ring.py" --workers 8
python "$p/round10_ring_score.py" score
python "$p/round10_replica.py" --workers 8
python "$p/round10_replica_score.py" score
~~~

上面各项写入 runs/round10。双头模型单独使用第九轮逐图预测归档，归档内相对路径形如 i1/sparse/图像编号.npz。准备好 results/round9/i1，在未创建 results/round10/presence 的独立副本中执行以下命令。

~~~bash
python scripts/paper/round10_presence.py run --archive ../PIERS_20261227_R9_predictions.tar.gz
python scripts/paper/round10_curve.py compute
~~~

实际重跑可能因 GPU、依赖和浮点运算产生微小变化。代码在评分前固定了样本和实验臂，验证时会主动检查已有协议、文件散列和历史基线。新运行与归档统计请分开存放。
