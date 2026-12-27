# PIERS 的研究边界与第六轮对照实验

2026 年 12 月 27 日核对。下表收录 17 篇 2025–2026 年主会论文。CVPR、ICCV 链接指向 CVF 主会收录的论文正文，ICLR、NeurIPS 链接指向正式论文集。未将研讨会、Findings 或仅有预印本的工作计入。表内“检验”均为 PIERS 的实验设计，论文原作者没有据此评测 PIERS。

发表时间按正式会议届次和主会月份标注。相应会期为 [ICCV 2025 年 10 月](https://iccv.thecvf.com/Conferences/2025/Dates)、[NeurIPS 2025 年 12 月](https://neurips.cc/Conferences/2025)、[ICLR 2026 年 4 月](https://iclr.cc/Conferences/2026) 和 [CVPR 2026 年 6 月](https://cvpr.thecvf.com/Conferences/2026/Dates)。文末另列两篇相关预印本及早期理论来源。

**先回答一个问题。** 在同一全景、同一候选集和同一预算下，根据现有证据选择的操作，能否比简单规则多纠正错误、少引入错误？I1 固定可改的像素数，I2 固定记忆读取量，I3 固定额外前向次数。三种预算量纲不同，各自检验。整机前后对比无法代替这些检验。

## 1. 全景语义底座

| 主会原论文 | 原文做法 | PIERS 的区别与检验 | 不可直接比较之处 |
|---|---|---|---|
| [OmniSAM，Zhong 等，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhong_OmniSAM_Omnidirectional_Segment_Anything_Model_for_UDA_in_Panoramic_Semantic_ICCV_2025_paper.pdf) | 用重叠滑窗构造伪视频，将 SAM2 记忆、LoRA、语义解码器和视场原型适配用于针孔图到全景图的迁移。 | PIERS 沿用其序列记忆。固定语义权重、窗口与标签映射，先测稠密记忆和 18 次基础前向，再切换检索和额外跨缝窗口。 | 原文研究无监督域适配。仓库的室外冻结迁移和室内监督适配是两套实验，均需使用本地同权重基线。 |
| [Denoise and Align，Chang 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Chang_Denoise_and_Align_Towards_Source-Free_UDA_for_Robust_Panoramic_Semantic_CVPR_2026_paper.pdf) | DAPASS 根据扰动一致性与邻域置信度过滤伪标签，并对齐高分辨率局部和低分辨率全局特征。 | PIERS 在推理时利用已有方向分歧和局部语义信息。可固定候选，分别移除邻域统计、方向分歧，检验跨窗信息是否超出单像素置信度。 | 原文在源数据不可用时利用无标签目标域做适配。PIERS 的冻结配置没有同等的目标域训练，室内还使用了标签。 |

## 2. I1　文本与语义何时能互相纠错

| 主会原论文 | 原文做法 | PIERS 的区别与检验 | 不可直接比较之处 |
|---|---|---|---|
| [Trident，Shi 等，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_Harnessing_Vision_Foundation_Models_for_High-Performance_Training-Free_Open_Vocabulary_Segmentation_ICCV_2025_paper.pdf) | 拼接滑窗特征，用 SAM 的空间相关性聚合 CLIP 特征，再将语义图转成点、框和掩码提示交给 SAM 细化。 | PIERS 分别保留原始文本候选和冻结语义概率，输出语义图与文本掩码。固定原始证据，做两个方向各自开关的四组对照，验证反向引导未重复回流。 | Trident 主结果为开放词汇语义预测，不能据此推断两个输出各自的纠错量。 |
| [OpenWorldSAM，Xiao 等，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/32fa3ddb3a6350cd1ab68e25f1c59982-Abstract-Conference.html) | 冻结 SAM2 与视觉语言模型，通过可训练模块接入类别或句子提示，处理多实例。 | PIERS 用 Grounding DINO 提框、SAM2 出掩码，另有固定语义头。将相同开放词表下的纯文本、简单融合、门控融合并列，分别统计源头已有类和缺失类。 | 原文在 COCO-Stuff 上训练新增参数。PIERS 的校准监督、额外检测器和目标词表均需披露，类别掩码 IoU 也不能代替实例 AP。 |
| [The Power of Prior，Zhang 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_The_Power_of_Prior_Training-Free_Open-Vocabulary_Semantic_Segmentation_with_LLaVA_CVPR_2026_paper.pdf) | 先用 LLaVA 筛选图中类别，再以图文响应构造和细化 SAM 提示。 | PIERS 可以锁定相同的原始候选，比较仅文本、仅语义、加性融合、双线性交互与多层感知机，区分候选召回与后续选择能力。 | 上游类别筛选会改变可召回对象。固定候选只检验决策阶段，无法证明提框或分割器本身更强。 |
| [When Confidence Fails，Liu 与 Liu，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Liu_When_Confidence_Fails_Revisiting_Pseudo-Label_Selection_in_Semi-supervised_Semantic_Segmentation_ICCV_2025_paper.pdf) | CSL 在置信度分布的特征空间构造样本相关的伪标签选择边界，减少高置信误判，并用随机掩蔽学习上下文。 | 同一批冲突像素先按最大置信度排序，再加入类别间隔、局部分布、检测和掩码置信度。锁定编辑数，单列高置信误改率和低置信纠正数。 | 原文训练半监督语义分割器。PIERS 只能将选择思路用于冻结候选，不能把上下文训练效果计作推理收益。 |
| [What Does It Take to Build a Performant Selective Classifier?，Rabanser 与 Papernot，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/71460926102fade443ea7ec89ae8a73a-Abstract-Conference.html) | 区分排序失误和分布偏移等误差来源。单个分数经过严格单调变换时，样本排序不变。 | 分别报告源域和迁移域的候选负对数似然、前 $K$ 项重合率和净纠错。单独测温度校准与加入跨模态特征的贡献。 | 选择性分类允许拒绝。PIERS 在两个提议之间做联合决策，三分类后验经温度缩放后再组合成净收益，排序可能变化。 |

## 3. I2　哪些历史特征值得保留

| 主会原论文 | 原文做法 | PIERS 的区别与检验 | 不可直接比较之处 |
|---|---|---|---|
| [Efficient Track Anything，Xiong 等，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Xiong_Efficient_Track_Anything_ICCV_2025_paper.pdf) | EfficientTAM 对局部空间键和值做平均池化，保留对象指针后再计算交叉注意力。 | 第六轮在每个 8×4 小块保留一个真实 token 及其位置。相同分块下比较均值、距均值最近、最远和随机的代表，区分覆盖、特征与位置三个因素。 | 原文还改变编码器并训练视频跟踪模型。借鉴池化的局部对照不能称为复现整套 EfficientTAM。 |
| [Efficient-SAM2，Zhang 等，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aaa0ac4253da75faf9b0dc0dda062612-Abstract-Conference.html) | 首次回读记忆时按层记录平均注意力最高的 token，后续复用稀疏索引，另有编码器窗口路由。 | PIERS 的历史伪标签排序和分块代表均可与首次回读显著性比较。计入首次稠密回读及排序开销，报告每层实际读取量和总量。 | 第六轮的 `reuse` 缓存原检索器的索引，不能标为原论文的注意力显著性算法。视频前景跟踪的速度不能直接换算成全景语义推理速度。 |
| [FLoC，Cho 等，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a87d3a6b4884108c0dff392c1c7e2d82-Abstract-Conference.html) | 将预算内视觉 token 选择建模为设施选址问题，用惰性贪心兼顾代表性和多样性。 | PIERS 通过固定空间分块约束覆盖。可用同样的特征与预算，比较全局代表选择和分块选择，同时测重构误差、稀有类 IoU、边界质量与延时。 | FLoC 面向长视频理解。设施选址的目标函数保证不能转为分割 mIoU 保证。 |
| [STTM，Hyun 等，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Hyun_Multi-Granular_Spatio-Temporal_Token_Merging_for_Training-Free_Acceleration_of_Video_LLMs_ICCV_2025_paper.pdf) | 四叉树由粗到细确定空间合并粒度，跨帧在重叠区域内进行有向配对合并。 | 把固定块与按块内方差细分的自适应区域比较。固定总数、代表点准则与位置编码，检查高方差区域和小类是否得到更多覆盖。 | 原文优化视频语言模型。相邻 ERP 滑窗有已知坐标偏移，跨窗配对须先按全景坐标对齐。 |
| [HTTM，Wang 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_HTTM_Head-wise_Temporal_Token_Merging_for_Faster_VGGT_CVPR_2026_paper.pdf) | 对相邻帧的局部时空块按注意力头合并 token，减少所有头使用相同合并结果造成的特征重复。 | 第六轮在投影前共享代表索引。可先量化各头对同一批代表的注意力覆盖，再对比共享索引与逐头选择。 | 原文面向 VGGT 三维重建。逐头索引需改写投影后的注意力计算，要计入索引、重排和缓存开销。 |

## 4. I3　在哪个视窗补看

| 主会原论文 | 原文做法 | PIERS 的区别与检验 | 不可直接比较之处 |
|---|---|---|---|
| [Looking Beyond the Window，Lee 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lee_Looking_Beyond_the_Window_Global-Local_Aligned_CLIP_for_Training-free_Open-Vocabulary_CVPR_2026_paper.pdf) | GLA-CLIP 扩展跨窗键值以共享全局上下文，处理独立滑窗的语义不一致。 | 在相同 ERP 上比较仅重用已有窗口信息、固定跨缝补看、基于分歧的补看。将左右接缝带与其余区域分开评分。 | 原文处理 CLIP 滑窗间的语义差异。普通窗口边界和 ERP 周期接缝的几何条件不同。 |
| [Coverage Optimization for Camera View Selection，Chen 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Coverage_Optimization_for_Camera_View_Selection_CVPR_2026_paper.pdf) | CONVERGE 从信息量近似得到对欠覆盖几何区域的偏好，用于选择重建相机视角。 | PIERS 用已有窗口的覆盖权重描述上下文。比较固定居中、仅几何、仅分歧、两者联合，检验偏离中心是否真的有益。 | 重建可增加可见几何。ERP 重裁剪重复使用同一图像，只改变上下文与物体在窗口内的位置。 |
| [B³-Seg，Kamata 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Kamata_B3-Seg_Camera-Free_Training-Free_3DGS_Segmentation_via_Analytic_EIG_and_Beta-Bernoulli_CVPR_2026_paper.pdf) | 在三维高斯场景中，以 Beta–Bernoulli 后验和解析期望信息增益选取下一视角，使用 Grounding DINO、SAM2 和 CLIP 重排更新分割。 | PIERS 的语义补看在文本协同之前完成。固定五个候选、融合器和一次前向预算，检验操作前的分歧能否预测补看后的实际纠错量。 | 该文的近似保证依赖特定概率模型与信息增益目标。PIERS 的分歧乘覆盖权重是启发式分数，尚无等价的观测模型。 |
| [Splat Feature Solver，Xiong 等，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5964241160e5eb822964f9ca2f8d4036-Abstract-Conference.html) | 将多视角特征投影建模为稀疏线性逆问题，以正则化稳定求解，再利用特征聚类过滤噪声。 | 先锁定同一跨缝窗口，比较均匀平均、中心加权与依据既有重叠预测一致性降权。只改变融合器，观察接缝改善是否伴随内区退化。 | PIERS 有直接的二维 ERP 对齐关系。概率加权与三维特征逆问题不同，原文误差界不适用。 |
| [MV3DIS，Zhao 等，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_MV3DIS_Multi-View_Mask_Matching_via_3D_Guides_for_Zero-Shot_3D_CVPR_2026_paper.pdf) | 将粗三维区域投影到各视图，按帧和掩码可见性筛选候选，以深度一致性、可见性加权匹配。 | 在 ERP 共享可见域计算重叠比例和候选一致性，比较硬删除低重叠候选与连续降权，单列截断目标的误删率。 | 本任务没有深度遮挡真值，窗口截断只描述裁剪几何。三维实例 AP 不能搬到语义分割表中。 |

## 5. 第六轮能检验什么

以下按研究脚本解释可检验的命题。发布版数值来自 [README](../../README.md)，第六轮脚本中的候选方法需凭独立结果账本判断。涉及标签的分析必须在决策冻结后完成。

### 首先验证 I1 能否同时改善两个输出

WildPASS 原生 8 类的完整配置较原始配置提升 20.01 个百分点，其中 curb、crosswalk、truck、bus 在 13 类源域语义头中没有专用通道。这个差值混合了新增类别覆盖与原有类别纠错。第六轮 [联合决策](../../scripts/paper/round6_joint.py) 与 [离线评分](../../scripts/paper/round6_joint_score.py) 使用固定冲突候选。WildPASS 的去重子集仅评估映射后的有效候选，不能混入原生 8 类主表。

对每个冲突像素，记 $p_c$ 为文本提议正确的概率，$p_h$ 为原语义正确的概率，剩余概率表示两者都错。在语义采纳必然接受相应文本、两种错误代价权重为 $1$ 和 $\lambda$ 时，采用提议的期望净收益为

$$
g = p_c-p_h-\lambda\max(1-2p_c,0).
$$

前两项衡量改对与改错。若保留原语义，文本可自选接受或拒绝，最小期望错误为 $\min(p_c,1-p_c)$。语义改写后必须接受文本，错误为 $1-p_c$，相减得到惩罚项。给定逐像素可加损失、固定候选和**恰好** $K$ 次编辑，选最大的 $K$ 个 $g$ 对估计后验下的这个目标最优。若预算改成**至多** $K$ 次，应跳过负收益候选。[Jitkrittum 等，NeurIPS 2023，命题 3.1](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html) 给出分类级联中比较条件正确率差的依据。上式是针对 PIERS 约束的推导，无法推出真实后验校准或 mIoU 单调改善。

- **分开验证交互与决策。** 用相同 $K$ 比较双线性、加性、单侧输入与 MLP。再固定双线性后验比较 $\lambda=1$ 与 $\lambda=0$。脚本中 `uncoupled` 仍保留“语义采纳必然接受文本”的约束，仅移除排序惩罚。完整解除约束需要另测两个输出独立决策。
- **同时报告代价。** 公布改对数、改错数、有效编辑数、候选文本错误数、语义 mIoU 和有完整掩码评分的 11 类文本 IoU。若联合得分改善而其中一个输出退化，结论应写成权衡。相同原始 $K$ 不保证去掉忽略像素后有效数相等。

### 再验证 I2 的代表性是否传递到语义输出

在 [视觉实验脚本](../../scripts/paper/round6_vision.py) 中，每个 8×4 块含 32 个特征。对块 $T$ 中一个真实代表 $z_j$，有

$$
\sum_{i\in T}\lVert z_i-z_j\rVert^2
=\sum_{i\in T}\lVert z_i-\bar z_T\rVert^2
+|T|\lVert z_j-\bar z_T\rVert^2.
$$

因此选距均值最近的真实 token 可最小化**块内固定归属的平方误差**。脚本的重构诊断允许每个 token 在全帧所有代表中寻找最近点，归属已变化。注意力还依赖查询、位置和归一化，需分别检验重构、语义精度和边界保留。

对同一历史帧保留 128 个 token，固定实际读取序列和前向次数，比较原检索复用、块内最近与最远代表。最远代表是压力测试，单独胜过它不能证明优于原检索。建议增补块内随机、均值池化以及显著性基线。发布版 [整机开关对照](../../results/paper20261109/full_I2_toggle.json) 为 −0.0663 个百分点，95% 区间为 [−0.5544, +0.3502]。输入长度上限缩小 32 倍时，历史稠密特征仍驻留。应实测峰值显存、检索耗时和整机耗时。

### 最后验证 I3 的选窗是否比固定居中更有效

[历史同预算实验](../piers/INNOV3_成果文档_接缝按需补看.md) 的自适应与均匀方案在 DensePASS100 均为 60.4619%。[发布版组合实验](../../results/paper20261109/memory_component_accuracy.json) 的 60.1447% 到 60.5018% 比较零次与两次补看，两项证据回答不同问题。

1. 使用 [视觉评分脚本](../../scripts/paper/round6_vision_score.py) 的同一组五个候选。先按 18 次基础预测锁定决策，再离线跑齐五个结果。每种记忆策略实际用 23 次前向，部署时只执行选中窗口的策略对应 19 次。均匀基线先平均混淆矩阵再算 mIoU，另报一次固定种子随机采样。
2. 先统计联合规则与居中规则选中不同窗口的图像数。比较仅几何、仅正反扫分歧、联合与固定居中，分别报告左右各 128 列接缝带及全图 mIoU。若所有图都选同一窗，数据只能说明这些策略产生相同决策。若候选确有分化，再用离线标签测可获得的净纠错空间，禁止用标签选部署窗口。
3. 对同一批图像比较“联合减居中”在不同记忆策略下的差值。只有差中之差的配对区间支持正交互，才有证据称 I2 与 I3 相互增强。相邻帧按路线、室内多视角按房间分组复核。DensePASS 已用于开发，正向发现应在冻结策略后的新场景验证。

## 6. 相关预印本与理论使用边界

- [PanoTVP，Zhu 等，2026-12-15](https://arxiv.org/abs/2612.24028) 已把源域视觉提示、文本检索和兼容度门控残差用于全景开放类别识别。公开日期晚于仓库 11 月归档，列为同期工作。可主张的差异集中在双输出决策及避免证据回流，宽泛的“首次图文协同”缺少依据。
- [SAP，Jiang 等，2026-03-13](https://arxiv.org/html/2603.12759v1) 使用固定轨迹的重叠透视视图和 SAM2 记忆传播处理 4K 全景实例分割。可借鉴固定轨迹对照。提示式实例掩码与无提示语义图的评分对象不同。
- [Golovin 与 Krause，Adaptive Submodularity，定理 5](https://arxiv.org/pdf/1003.3967) 的等成本贪心近似保证要求相对观测分布满足自适应单调性和自适应次模性。跨缝融合可能改坏原预测，两个窗口也可能相互补充。未证明条件前，不能给 PIERS 的 mIoU 或净纠错量标注 $1-1/e$ 保证。

## 7. 三项优先复验

1. **I1**　固定每图候选和原始编辑数，按源域验证、DensePASS、去重 WildPASS 分开比较未校准、源域温度校准和双线性交互。同步报候选负对数似然与净纠错，目标域标签只参与离线评分。
2. **I2**　固定每历史帧 128 个位置，先在相同 8×4 块内比较最近代表、随机代表和均值池化，再单独改变分块方式。记录实读 token、重构误差、边界质量和端到端延时。
3. **I3**　先固定居中补看并缓存融合前概率，比较平均、中心加权与重叠一致性加权。再用同一融合器评价五选一策略，报告相对固定居中的接缝和全图配对差值。
