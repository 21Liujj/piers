# 第十四轮　关闭 I1 时，I2 与 I3 能否共同降低开销并提高精度

**在室内 SPAN8 和单张 A800 上可以。** 主表只比较原始 OmniSAM 室内适配基线、仅开启 I2、同时开启 I2 与 I3。三组使用同一份八类解码器和相同的已训练 LoRA，全部 FP32、单张推理，关闭 I1、文本模型和新增输出校准，未重新训练。基线沿用原始稠密推理规则，使用室内适配权重。结果不能外推到未经适配的街景权重或某款移动芯片。

## 统一对照

| 模型 | 窗口 | 累计记忆 token | 八类 mIoU | 平均 ms | P95 ms | 峰值已分配 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 原始稠密 OmniSAM | 18 | 73,728 | 37.645% | 579.17 | 610.77 | 901.09 |
| 仅 I2 | 18 | 4,608 | 42.554% | 543.56 | 577.22 | 901.09 |
| **I2 ＋ I3** | **12** | **768** | **46.231%** | **208.64** | **224.58** | **534.13** |

- 开启 I2 后，仍按九窗正反两次扫描，每个历史窗由 1,024 个位置缩至 64 个。累计输入由 2 × (1 + … + 8) × 1,024 降到 2 × (1 + … + 8) × 64。记忆 token 减少 93.75%，全图精度提高 4.909 [4.243, 5.564] 个百分点。峰值显存未下降，因为注意力序列长度只是整个进程峰值的一个影响因素。
- 联合方案采用四条同向三窗历史，恢复稀疏键在原网格中的位置，周期裁剪并在 GPU 上加权融合。累计输入为 4 × (1 + 2) × 64。相对稠密基线，mIoU 提高 **8.585 [7.866, 9.336] 个百分点**，显存峰值减少 **366.96 MiB（40.72%）**，平均时延降低 **63.98%**，加速 **2.78 倍 [2.70, 2.85]**。差值按未舍入数值计算。
- 联合方案比仅 I2 高 3.677 [3.215, 4.212] 个百分点。两者还改变了位置编码、历史长度、窗口数量和融合实现。此差值代表整个配置变化。扫描方向的独立效应见[同预算双因素验证](round13_factor.md)。累计 token 只计记忆注意力的输入序列，不能换算成实测 HBM 流量。

## 证据和复核

精度采用 Area5 全部 373 张，155,096,619 个有效像素，先汇总混淆矩阵再平均八类 IoU。按 68 个房间名称组配对重采样 10,000 次。名称组不能保证物理房间独立。原始基线本轮[重新推理](../../scripts/paper/round14_original.py)，先封存预测，之后读取真值。仅 I2 和联合方案使用[第十三轮冻结的未校准输出](../../results/round13/transfer/paired.npz)中 legacy18_raw 和 c4_index_raw。使用相同图像次序、标签哈希和逐图各类真值计数。

历史稠密基线为 37.642358%，本轮复跑为 37.645318%。两次 373 张的逐图混淆计数都有差异，净增加 621 个正确像素。未确定漂移来源，保留历史值并以本轮重跑作主对照。主结论在两个基线下方向一致。

[计时程序](../../scripts/paper/round14_edge.py)另在 12 个不同房间名称组中各取一张，对三组按正序和反序各测一次。每个区块以独立进程加载，在两张额外图像上预热。CUDA 同步，从读取已缓存的 PNG 到得到 CPU 类别图，包含各自预处理、前向、融合、传回和路径内检查。排除模型加载、文件写出、读取标签与进程检查。P95 来自 24 次观测，加速比区间按 12 张配对图重采样。显存取 PyTorch 峰值分配，不含驱动上下文和保留空闲池。单卡服务器结果尚不能证明端侧帧率、功耗或持续运行温度达标。

[统计结果](../../results/round14/edge/metrics.json) · [时间与输入清单](../../results/round14/edge/protocol.json) · [原始混淆计数](../../results/round14/original/paired.npz) · [独立开关测试](../../results/round14/edge/smoke.json)

## 独立理论章节

1. [I1 文本与语义协同](round14_i1_theory.md)推导类别存在性和条件召回、圆周随机偏航、整图风险、投票、像素交换及退回条件。I1 作为可选功能单独研究，不进入本轮主表。
2. [I2 稀疏记忆](round14_i2_theory.md)从位置编码、注意力分布和输出扰动推到判决稳定条件，区分记忆序列、实际访存与显存峰值。
3. [I3 圆周观测](round14_i3_theory.md)给出覆盖、偏航等变、历史深度均衡及预算界，解释接缝改善为何会被内部退化抵消。

## 复现与模块开关

在仓库根目录运行以下 CPU 核验。理论脚本含构造反例或存档数值检验，不能替代设备复测。

~~~bash
python -B scripts/paper/round14_i1_check.py
python -B scripts/paper/round14_i2_check.py
python -B scripts/paper/round14_i3_check.py
python -B scripts/paper/round14_score.py verify
~~~

[单图入口](../../scripts/paper/round14_predict.py)默认 I1 关闭、I2 和 I3 开启、输出头 raw。另测了只开 I3 的接口与令牌数，未列为精度结论。按[室内环境说明](../../REPRODUCE_INDOOR.md)准备发布的 Stage1 权重和 1024 × 512 输入。以下三条推理命令均不需要下载或加载 Grounding DINO。IMAGES 指向 Area5 images 目录。

~~~bash
export PYTHONPATH="$PWD/src:$PWD/scripts/paper:$PWD/scripts/piers:$PWD/experiments/paper20261109/runtime"
python scripts/paper/round14_predict.py --weights "$STAGE1" --image "$INPUT" --output base.png --i2 off --i3 off
python scripts/paper/round14_predict.py --weights "$STAGE1" --image "$INPUT" --output memory.png --i3 off
python scripts/paper/round14_predict.py --weights "$STAGE1" --image "$INPUT" --output edge.png
python scripts/paper/round14_original.py --weights "$STAGE1" --images "$IMAGES" --labels "$SPAN8_PREP"
python scripts/paper/round14_edge.py --weights "$STAGE1" --images "$IMAGES"
~~~

最后两条需要独立运行目录，前一条为批量质量复跑，后一条独占 GPU 计时。可选文本功能使用历史室内门控与校准器，和 DensePASS 上探索的 I1 统计模型有不同的适用类别。
