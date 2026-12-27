# 第九轮复算与运行说明

## 离线复算

在仓库根目录运行两条命令。建议使用 Python 3.11 和 NumPy 2.x，无需 GPU。

```bash
python scripts/paper/round9_i1_verify.py results/round9
python scripts/paper/round9_verify.py results/round9
```

第一条检查 I1 五折图像分组、旧策略重放、各区域计数和配对置信区间。第二条检查 I2 新旧混淆矩阵、索引记录、全景相位实验，以及 I3 的地点、图像、冻结的分歧排序、预测头文件和各区域区间。I2、I3 均固定分母为 13 类，类别并集为零时 IoU 置零。复算统计无法代替重跑感知模型。

| results/round9 内的位置 | 关键证据 |
|---|---|
| i1、i1_fit 下的 sparse/score 和 dense/score | 逐图 11 类计数、空查询、区域对照。五折模型位于 i1_fit |
| i2 | 80 地点的分配与重复读取统计 |
| i2_rope、circle | 两个数据集的逐图配对混淆、原索引与相位对照 |
| views、repeat | 抽样清单、检查点与原始预测散列 |
| fusion | 初次拟合设计、条件选择器和连续融合系数、冻结记录和逐图混淆 |
| heads | 同容量四种输入各三个种子、原组和换帧组对照。h 的轴依次为图像、方法、区域和 169 个混淆单元。区域依次为整图、左右各 128 列、各 32 列。high 标记同批分歧较高的一半 |

公开目录保留统计、分组信息和模型文件散列。模型参数、完整逐像素预测和原始数据独立归档。无权重时仅核对清单与计数，无法在本地重新拟合或重建全部原始预测。

## 完整实验的执行顺序

使用[第六至八轮说明](round6_reproduce.md)所列数据和研究版环境。以下命令在具有完整旧记录且 runs/round9 尚不存在的副本上运行。预测文件按排他方式新建，避免覆盖。旧记录中的路径和清单散列要求原目录结构，另行迁移要同步核对。保留原任务分阶段评分，先固定预测再加载评价标签。训练所需标签与评价标签各自管理。

```bash
set -eu
cd /root/autodl-tmp/piers-research
export PATH=/root/autodl-tmp/piers-v6/bin:$PATH
export PYTHONPATH="$PWD/src:$PWD/scripts/paper:$PWD/scripts/piers:$PWD/experiments/paper20261109/runtime"
export PIERS_WEIGHTS_ROOT=/root/autodl-tmp/weights
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p=scripts/paper
python "$p/round9_i1.py" predict --workers 4
python "$p/round9_i1.py" score --workers 4
for stage in train predict score
do
    python "$p/round9_i1_fit.py" "$stage"
done
for exp in round9_i2 round9_i2_rope round9_circle
do
    python "$p/$exp.py" infer --workers 8
    python "$p/$exp.py" score
done
python "$p/round9_views.py" --workers 8
for stage in fit predict score
do
    python "$p/round9_fusion.py" "$stage"
done
python "$p/round9_repeat.py"
for stage in train predict score
do
    python "$p/round9_heads.py" "$stage"
done
```

I1 依赖第三轮既有双分支结果，不重跑文本检测。I2 依赖第八轮同图配对稠密基准及原类别保护策略的冻结预测。I3 用 86 个 SynPASS 地点的标签拟合，选择器和混合器在复测前固定。同地点第二帧只增加帧数，未扩大独立地点数。额外预测头的训练与评价均单列。并行进程有诊断开销，本次日志不用于硬件测速。
