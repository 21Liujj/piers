# PIERS 第九轮文献对照与实验判据

2026 年 12 月 27 日核对。以下 9 篇与[第六轮收录的 17 篇](round6_related.md)无重复。CVPR、ICCV 以 CVF 主会正文或会议论文页核对，NeurIPS 2026 以主会日程中的论文题名、作者和摘要核对。未计入研讨会、Findings 或仅公开预印本的工作。各节的实验与判据来自 PIERS 脚本或下文明确标出的建议，原论文没有评测 PIERS。

**第九轮最值得检验的是新增证据带来的独立收益。** 掩码可以多补一些像素，稀疏记忆可以多覆盖一些位置，接缝也可以多看一个窗口。要分别判断文本证据、历史位置与视角差异是否有用，需要给对照组相同的可选区域、读取量或观测。

## I1　互斥类别冲突与空间修复

[免训练规则](../../scripts/paper/round9_i1.py)固定 DensePASS100 的 11 个互斥类别及已有语义图。文本掩码与语义图同类的像素构成种子。修复沿含种子的同类语义连通域扩展，也允许在同类文本掩码膨胀半径 128 像素内采纳语义预测。局部投票可以保留有邻域支持的原文本像素。水平方向跨缝连通，整图没有文本掩码的类别不能凭空补出。每个像素最多保留一类，允许全部不选。

| 主会论文与已有做法 | R9 可借鉴的对照 | 结论边界 |
|---|---|---|
| [DCR-SAM，Liao 等，NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/149034) 将多个独立概念的掩码重叠归因于缺少类别间竞争。模型动态对齐文字与视觉表示，使用稠密竞争头和可学习背景项。 | 固定 11 个查询，按修复前的零、单、多掩码覆盖分别汇总 TP、FP、FN。多覆盖区看竞争能否减少误报，零覆盖区看空间补全是否增加真阳性，另查整图缺失类别的误报。 | 原文学习 SAM 3 的多类表示。PIERS 规则只处理既有输出，语义图保持冻结。互斥竞争已有先例，不能把结果推广到“车”和“车轮”等允许同时成立的提示。 |
| [E-SAM，Zhang 等，ICCV 2025，第 3.3 节](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_E-SAM_Training-Free_Segment_Every_Entity_Model_ICCV_2025_paper.pdf) 按相对重叠面积处理冲突。小重叠从大掩码中移除，较大重叠利用更密采样得到的掩码指导分离。 | 对照第八轮仅消歧的 `consistency`、仅保留原文本范围的 `strict` 与允许扩展的 `repair`。建议再按冲突面积分层，检查小物体是否被邻近大区域吞并。 | 原文面向无类别实体，能调用额外点提示生成的掩码。PIERS 在缓存的类别掩码上操作，任何额外提示都需另计开销。 |
| [LPOSS / LPOSS+，Stojnić 等，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Stojnic_LPOSS_Label_Propagation_Over_Patches_and_Pixels_for_Open-vocabulary_Semantic_CVPR_2025_paper.pdf) 先在图像块之间传播标签，再用位置邻域和像素外观构图细化边界，同时评估 Boundary IoU。 | 先将含种子的连通域扩展 `seeded` 与定半径扩展 `dilated` 分开，再比较二者并集形成的 `support_projection` 与加入文本局部投票的 `repair`。建议补查薄物体和类别边界的误扩张。 | 原文进行图上的标签传播。PIERS 的连通域与邻域占比规则没有学习外观相似度。若只胜过直接求交，仍可能主要受益于扩大可预测区域。 |

**主比较与归因分开报告。** 稀疏配置下，按全体有效像素汇总每类计数，再对 11 类 IoU 取宏平均。预设主比较是 `repair − intersection`。另看 `repair − support_projection`，判断局部文本投票能否进一步改善语义扩展结果。负查询指该图真值没有该类，主误报口径为至少预测 16 个有效像素。稠密与稀疏为同图重放。

[有监督版本](../../scripts/paper/round9_i1_fit.py)用 DensePASS 五折按图交叉拟合，同一全景的所有版本均排除在本折训练之外。比较 `joint_support` 与 `semantic_support`、`limited_head_support` 时，三者共享允许预测的空间范围。后两组的输出仍受文本支持范围约束，差值只衡量在此约束下给决策头增加证据的价值。该组须与免训练规则分表。

## I2　稀疏记忆的预算分配、相邻冗余与位置编码

[读取调度](../../scripts/paper/round9_i2.py)在历史 SynPASS 80 个地点使用相同的 18 次基础前向。两个方向各有 8 次非空回读，每次读取 576 个 token，合计 9,216 个。`flat` 在当步各历史窗口间均分，`fresh` 给最近窗口双份权重，在类别保护的各阶段内依次优先选择当步尚未覆盖的全景网格、该方向历史块中尚未读取的原索引和高熵位置。已有 8 个历史窗口时，`flat` 每窗读取 72 个，`fresh` 从较早的 7 个窗口各读 64 个，从最近窗口读 128 个。每步预算固定，配额随窗口数和先后顺序变化，图像内容主要影响配额内的选择。

| 主会论文与已有做法 | R9 可借鉴的对照 | 结论边界 |
|---|---|---|
| [TeMPO，Lai 等，NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/155265) 显式记录早先已交给语言模型的视觉证据，通过残差能量贪心选择与邻域融合，减少相邻帧反复保留相同内容。 | 分开记录当步重复的全景网格数 `duplicate_cells` 和跨步重读的历史索引数 `repeated_indices`。建议固定配额后分别关闭两项优先规则，再检查 13 类 mIoU。 | 原文按视觉表示衡量信息增量。PIERS 记录坐标与索引，几何重合不保证上下文或特征相同。重读减少也可能丢掉持续有用的证据。 |
| [FrameFusion，Fu 等，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Fu_FrameFusion_Combining_Similarity_and_Importance_for_Video_Token_Reduction_on_ICCV_2025_paper.pdf) 研究相邻帧对应位置的余弦相似度，先在浅层合并相似 token，再按重要性剪枝。 | 建议先将不同裁剪中的局部坐标映射回等距柱状投影图（ERP），再比较同网格与异网格的特征相似度。按已有高、低水平纹理分组，检查同一坐标是否足以代表内容重复。 | 视频同一局部下标与移动窗口同一全景位置的含义不同。R9 选择真实历史 token，未执行跨帧特征合并。几何重复率不能直接折算为可省的计算量。 |
| [V-CAST，Lin 等，NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/155578) 用帧表示轨迹的局部曲率识别转折段并增加预算，保留入选 token 的原坐标，避免合并后位置错配。 | 将配额与位置编码分开检验。建议在同一 576 预算下增设只提高最近窗口权重的组。已有[位置实验](../../scripts/paper/round9_i2_rope.py)恢复每个历史窗口 128 个位置及索引复用，按原 64×64 局部下标选择记忆键的旋转位置编码（RoPE）相位。 | R9 的最近窗口权重不估计轨迹曲率。视频语言模型的位置系统与 SAM 2 记忆交叉注意力不同。原局部下标用于旋转相位，全景网格用于计算覆盖，两套坐标各有用途。 |

**先核对等总量，再核对单次峰值。** 第八轮每历史窗口取 128 个，非空回读长度随历史增长，单次最大 1,024 个，累计同为 9,216 个。[配对评分](../../scripts/paper/round9_i2_score.py)的默认主比较 `flat − 第八轮稀疏` 检验整套调度变化。`fresh − flat` 固定总量与峰值，同时改变最近窗口权重和两项去重规则，无法据此单独归因。[RoPE 复核](../../scripts/paper/round9_i2_rope_score.py)另与第八轮同配额版本比较。递归推理可能改变之后的特征与入选位置。注意力入口长度、索引数量、实测延迟和显存需要分别报告。

## I3　固定跨缝视窗后，如何融合两份预测

[视窗采集](../../scripts/paper/round9_views.py)先执行 18 次基础前向，再对每图执行同一次居中跨缝补看。补看覆盖 ERP 左右各 256 列，主评价带为左右各 128 列，另查各 32 列核心区和整图。已有正反扫的总变差（TV）在补看前可得，基础与补看预测间的 TV 只能用于补看后的融合。

| 主会论文与已有做法 | R9 可借鉴的对照 | 结论边界 |
|---|---|---|
| [AdapToPASS，Debnath 等，NeurIPS 2026](https://neurips.cc/virtual/2026/loc/sydney/poster/151962) 以局部上下文歧义调节球面注意力，结合双焦球面表示与边界监督处理视场、分辨率及视角变化。 | 同时检查整图、接缝带和高分歧子组。高分歧组按每张图接缝带补看前的平均方向 TV 在各数据集内取前半，观察改变上下文后哪些样本受益。 | 原文训练球面模型并测试未见变换。PIERS 从同一张 ERP 重裁剪，两个方向共享输入与权重。TV 是分歧统计量，不能解释为经过校准的错误概率或对任意相机旋转的鲁棒性。 |
| [VGGT-360，Yuan 等，CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36939) 按梯度估计几何不确定性，在重建中使用结构置信度，对重叠三维点按相关性加权。[补充材料表 1](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yuan_VGGT-360_Geometry-Consistent_Zero-Shot_CVPR_2026_supplemental.pdf)另测视图边缘带宽和邻近视图数。 | 在固定窗口上比较均值、仅补看、余弦平方渐变、仅几何拟合和含分歧特征的学习融合。观察接缝中心获益是否伴随补看窗口边缘损失。 | 原文在注意力中增强透视视图边缘，最终融合三维点。PIERS 的跨缝窗口中心恰在 ERP 接缝，余弦权重在该窗口两端衰减。两种边界与加权对象均不同。 |
| [OPCC，Cai 等，ICCV 2025，第 3.2 节](https://openaccess.thecvf.com/content/ICCV2025/papers/Cai_Unsupervised_Histopathological_Image_Semantic_Segmentation_with_Overlapping_Patches_Consistency_Constraint_ICCV_2025_paper.pdf) 在重叠裁剪的对应位置计算特征余弦相似度，用其均值约束全局上下文相似度。 | 同样使用两份预测，对比先平均再拟合的 `equal_fit` 与保留两份独立输入的 `paired_fit`，检查保留视角身份和差异是否有额外价值。 | 原文研究病理图像，重叠一致性用于训练编码器，重要性加权用于跨层特征融合。PIERS 固定语义网络，比较推理输出如何组合。该差值也不能单独证明某个 TV 特征有效。 |

**区分补看、融合和监督的作用。** [概率融合](../../scripts/paper/round9_fusion.py)在 86 个 SynPASS 地点使用标签拟合，在另外 80 个地点及 DensePASS100 评估。主比较为接缝带的 `learned − legacy` 与 `learned − cosine`，均共享同一次补看。相对 `base` 的改善还包含额外前向的贡献。[同容量预测头](../../scripts/paper/round9_heads.py)另以这 80 个地点的[重复取帧](../../scripts/paper/round9_repeat.py)检验 `paired_fit − equal_fit`，保留仅基础视图和仅补看视图的拟合对照。重复取帧只增加图像，不能增加独立地点数。两类拟合实验都用到 SynPASS 标签。
