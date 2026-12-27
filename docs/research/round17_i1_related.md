# I1　两个分支都支持首选类时，次高类能否揭示歧义

[R16 误差审计](round16_i1_audit.md)发现，原双头在六种划分下持续误报的 13 个图像类别对中，257,483 个有效语义误报像素里有 193,499 个也得到同类文本支持。该比例为 75.15%，仅描述事后选出的困难子集。例如一处被两路同时判成人行道的区域，标注主要是道路。在两路已经同意的位置，另一种解释也获得文本支持，是否能帮助识别误报？

## 三篇原文的依据与边界

| 正式论文与原文位置 | 论文实际检验了什么 | 对本轮的启发与限制 |
|---|---|---|
| [Wang 等，Dual Semantic Guidance for Open Vocabulary Semantic Segmentation，CVPR 2025，第 5 页](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Dual_Semantic_Guidance_for_Open_Vocabulary_Semantic_Segmentation_CVPR_2025_paper.pdf#page=5)，[第 8 页表 6](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Dual_Semantic_Guidance_for_Open_Vocabulary_Semantic_Segmentation_CVPR_2025_paper.pdf#page=8) | 掩码特征对比损失将区域平均特征与负样本拉开，并与忽略负样本的特征拟合等训练方式做对照。 | 判断目标时可同时考虑替代解释。原文在训练中构造负样本，R17 的次高类没有真假标签，也不会据此训练新的视觉编码器。 |
| [Qing 等，S2C2Seg，CVPR 2026，第 2–4 页](https://openaccess.thecvf.com/content/CVPR2026/papers/Qing_S2C2Seg_Semantic-Spatial_Consistency_and_Category_Optimization_for_Open-Vocabulary_Segmentation_CVPR_2026_paper.pdf#page=2) | 分析相似或共现类别的重叠激活，综合全局相似度、局部空间证据和跨视图一致性筛选类别，再按类别置信度融合全局与局部预测。 | [R13](round13_i1_related.md)已讨论空间一致性。这里关注其另一层含义，即同一位置可能支持多个提示。R17 保持词表不变，只检查由语义分支指定的一个竞争类，未复现原文的类别筛选与融合。 |
| [Huang、Hu 和 Jiao，Revisit the Open Nature of Open Vocabulary Semantic Segmentation，ICLR 2025，第 4–6 页](https://proceedings.iclr.cc/paper_files/paper/2025/file/17c89f4c14a4aa238616c126f5af19bb-Paper-Conference.pdf#page=4) | 用掩码匹配单列空间高度重合、类别名称不同的结果，分析近义词及开放词表中的标注歧义。 | 双重支持可能来自合理的语义重叠或边界混合。该文比较预测与标注，R17 在推理时只比较预测。仍按冻结的类别映射评分，不能把错误重命名为正确。 |

## R17 只增加一个观测量

按[计分前方案](../../results/round17/i1_compete/design.json)，在语义第一名为目标类 $c$ 的像素 $x$ 上，取语义第二名 $k(x)$。两者均须有独立文本查询。令 $T_j(x)$ 表示类别 $j$ 的二值文本掩码，定义

$$
A_c=\{x:\operatorname{top1}(x)=c,\ k(x)<11,\ T_c(x)=1\},\qquad
N_c=|A_c|,\quad B_c=\sum_{x\in A_c}T_{k(x)}(x),\quad z_c=\frac{B_c}{N_c+1}.
$$

竞争类由每个像素的语义排序决定，可随位置改变。次高类为 11 或 12 时无对应文本，直接排除。$N_c>0$ 时，$z_c$ 等于双重支持比例乘以 $N_c/(N_c+1)$，小区域的数值会收缩。$N_c=0$ 与有观测但 $B_c=0$ 都给出零，因此须另报支持量和零值来源。该量不等于误报概率，也无法识别两路都误判且竞争文本漏检的情形。

主比较在 DensePASS100 的 index10 路径上固定原划分、20% 名义风险和原局部动作，仅将 32 维双头扩展至 33 维，由拟合数据决定新特征的作用方向。只有实际缺席类报警数减少且正查询召回不降，才满足本轮联合目标。三篇论文均未直接验证这个统计量。同一开发集上的检验仍需独立城市或采集路线复验。
