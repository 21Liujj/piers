# I1 研究结论与毕业论文证据清单 · R17–24

本组关注一个问题。两个分支共同认错时，文本证据能否比单看语义分支更可靠地拒绝误报，并保留真实目标？当前有条件性改善，保留原双头作为开发对照。尚无充分证据把新门控作为默认部署方案。I2、I3 全程冻结，旧视觉基准单列。

## 1　先看有无独立增量

[相关工作与原文页码](round17_i1_related.md)给出竞争类别假设。另一个线索来自 [Li 等，Mask-Adapter，CVPR 2025，图 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Mask-Adapter_The_Devil_is_in_the_Masks_for_Open-Vocabulary_Segmentation_CVPR_2025_paper.pdf#page=2)，该文研究如何从掩码与上下文聚合区域特征。本组使用冻结视觉语言模型，通过移除、保留和位置对照检验上下文依赖，未训练该文的适配器。

设正查询存在概率为 $p$，原语义掩码在目标存在条件下的期望召回为 $r$。放行收益为 $pr$，单位误报代价的期望为 $1-p$。给定代价权重 $\lambda$，放行条件 $pr>\lambda(1-p)$ 在 $0<p<1,r>0,\lambda>0$ 下等价于 $\operatorname{logit}(p)+\log r>\log\lambda$。据此分别估计两头，独立校准阈值。[原始假设与边界](round15_i1_utility.md)解释拒答、局部写回和实际误报的口径。移除证据取完整窗口和擦除候选区后两个类别优势之差。每个优势都是本类相似度减最强其他类相似度。该差测量模型敏感性，不能直接解释为目标存在的因果效应。

DensePASS100 的 index10 原划分共 869 个正查询、231 个负查询。各折 40 张拟合、40 张校准、20 张检验。下表召回为正查询逐项像素召回的平均值，拒答计零。所有指标按未舍入结果计算。20% 为名义校准目标，实际测试误报数可以不同。

| 模型 | 误报次数 | 召回 | 关键观察 |
|---|---:|---:|---|
| 纯语义 31 维 | 26 | 64.678% | 召回强对照 |
| 原行中心化双头 32 维 | 25 | 64.120% | 固定开发对照 |
| [R17 竞争类别](round17_i1_compete.md) | 25 | 64.275% | 另查[同图三路径](round17_i1_transfer.md) |
| [R18 区域移除](round18_i1_clip.md) | 24 | 64.451% | 相对原双头召回 +0.330 个百分点，六划分仅一次同时达标 |
| [R21 等面积错位对照](round21_i1_control.md) | 24 | 64.004% | 平移后仍与目标重叠，难以隔离遮挡伪影 |
| [R22 三尺度平均](round22_i1_scale.md) | 24 | 63.960% | 主划分小目标收益集中在一项杆状物查询 |
| [R24 预测掩码自适应选窗](round24_i1_adaptive.md) | 22 | 63.825% | 假正像素少 186,676，召回也有损失 |

R18 相对纯语义少报两次，但召回低约 0.227 个百分点。相对原双头的查询掩码宏 IoU 增加 0.290 个百分点，原生全图 13 类 mIoU 只增加 0.023 个百分点，假正像素多 21,672。两类收益需要分开。六划分共用同一百张开发图，配对区间以固定预测为条件，未校正多重比较。R16 发现的 [13 项持续误报](round16_i1_audit.md)仍需从新样本和独立证据入手。

## 2　能否跨场景

固定 d18，DensePASS 60 张拟合、40 张校准。比较原几何门控与加入移除差的门控。两组只改变查询掩码是否返回，全图语义类别图不变。两域的标签支持和类别数不同，不能混合求平均。

| 数据 | 误报 | 正查询召回变化，百分点 | 查询掩码宏 IoU 变化，百分点 |
|---|---:|---:|---:|
| [R19 SynPASS 166 个地点，11 类](round19_i1_domain.md) | 12→10 / 50 | +0.231 | +0.935 [−0.205, +2.291] |
| [R20 WildPASS 去重 400 张，2 类](round20_i1_wild.md) | 19→16 / 30 | −1.730 | −0.367 [−0.685, −0.102] |

SynPASS 中两次撤回都来自第一组墙体，第二组误报数未变。WildPASS 去除了与 DensePASS 像素相同的 100 张图，仅在四类标注有效区评价道路和人行道查询，未标注区无法判断类别是否真的缺席。损失集中在人行道。[R23 去除可由几何预测的证据](round23_i1_residual.md)解释了特征换基与岭惩罚的区别，两域仍未同时达到少报保召回。历史实验已使用这些样本，不能据此宣布独立盲测通过。

## 3　计算与复算

A800 复用已有模型，未从头训练。R17 使用既有后验和文本掩码。R18、19 重新编码窗口。R20 重新执行 400 张稠密全景分割和窗口编码。R21、22、24 重新编码不同遮罩和尺度。R23 复用计数。R24 每查询先选一个窗口，仅编码完整、擦除两个视图，1,100 个查询需 2,200 个图像输入，R22 为 6,600 个。差值未包括候选窗搜索、语义分割和其余模块。缺少端到端延迟和功耗实测。

在仓库根目录用 Python 和 NumPy 运行。前两条各自检查同一组图上的不同路径。每份报告均链接到本轮输入或指标。命令重放存档，不要求 GPU。

~~~bash
python -B scripts/paper/round17_i1_compete.py verify
python -B scripts/paper/round17_i1_transfer.py verify
python -B scripts/paper/round18_i1_clip.py verify
python -B scripts/paper/round19_i1_domain.py verify
python -B scripts/paper/round20_i1_wild.py verify
python -B scripts/paper/round21_i1_control.py verify
python -B scripts/paper/round22_i1_scale.py verify
python -B scripts/paper/round23_i1_residual.py verify
python -B scripts/paper/round24_i1_adaptive.py verify
~~~

重新生成需要[运行环境](../../.agents/skills/piers-runtime/SKILL.md)、原图、原权重、R5、R10、R12、R13、R16 冻结中间量。保留原始运行目录。以下以新工作副本为例，先挂载输入，确认相应输出不存在。执行 R20 的 readgt 之前核验预测冻结文件。提取结果进入 runs，同名目录中的计数与摘要经校验后放入相应 results 目录，再执行对应脚本的 score。已发布目录用 verify。

~~~bash
W=/root/autodl-tmp/clip_cache/open_clip_pytorch_model.bin
python -B scripts/paper/round17_compete_extract.py
python -B scripts/paper/round17_transfer_extract.py
python -B scripts/paper/round18_clip_extract.py index10 --weights "$W" --batch 12
python -B scripts/paper/round18_clip_extract.py d18 --weights "$W" --batch 12
python -B scripts/paper/round20_wild_predict.py --workers 9
python -B scripts/paper/round20_wild_extract.py extract --weights "$W" --batch 12
python -B scripts/paper/round20_wild_extract.py readgt
python -B scripts/paper/round21_control_extract.py --weights "$W" --batch 4
python -B scripts/paper/round22_scale_extract.py --weights "$W" --batch 6
python -B scripts/paper/round24_adaptive_extract.py --weights "$W" --batch 6
~~~

## 4　作为硕士论文还缺什么

这是一份研究证据判断，不代表学院审核结论。现有材料能组织三章并支撑中期进展汇报。最终论文宜把未完成的验证写成明确的研究问题。

1. **I1 的独立增量最优先。** 在未参与开发的真实地点先去重、锁定标签映射与负例，再留出独立终评。覆盖墙体、人行道、围栏、交通标志和小目标，补充类别确实缺席的图像。优先使用现有权重，可微调轻量判决头。复查共同误报的语义混淆和标注歧义，避免拿这 13 项直接调参。
2. **固定准入标准。** 预先指定强语义、原双头、几何、全放四类对照中适用于该任务的组，统一误报预算、报告实际误报和假正像素。以独立地点为单位构造配对区间。只有在预先约定的风险下召回有可信收益，或在约定的召回容许损失内误报可靠下降，才推荐替换。容许损失须在看终评前确定。另查最差类别、阈值敏感性和跨地点稳定性。
3. **I2、I3 的结论保持边界。** [室内](round15.md)对照已区分融合临时显存与稀疏检索，[室外](round16.md)联合加速伴随显存上升。[补看](round16_extra.md)和低预算布局属于不同对照。若论文主张实际带宽下降，应补硬件访存计数。若主张已在端侧可用，应补目标设备的延迟、峰值和能耗，否则限定为 A800 测试。
4. **完整系统另列一表。** 同权重、同图、同精度、同计时边界下分别列原模型、I2、I3、I2＋I3 和可选 I1 的成本与任务收益，注明是否计入文本生成和缓存。功能模块不得借用关闭 I1 时的加速比。
