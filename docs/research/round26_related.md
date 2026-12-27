# I1　连续分数能否分开持续误报和真实目标

[R25](round25_i1_consensus.md) 有 10 个负查询与 591 个正查询在 90 次门控中都获放行。二值决定相同，分数仍可能不同。语义预测既选定遮除区域，又影响竞争类别，图文证据共享输入，不能把多次同意当成独立确认。

## 先检查排序能否改变

[Heng 与 Soh，ICLR 2026，Know When to Abstain，第 3.3、5 节](https://proceedings.iclr.cc/paper_files/paper/2026/file/3fe2a777282299ecb4f9e7ebb531f0ab-Paper-Conference.pdf#page=6) 线性组合距离分数与分类分数，在分布变化下检验拒答排序。其似然比解释有特定分布假设。[R26](../../results/round26/i1_scores/design.json) 将 15 个未舍入的召回收益与报警代价之比取对数后等权平均，再用独立校准折定阈值。它等价于按比值的几何均值排序，不能据此推断后验概率。若某负查询得分不低于同折的若干正查询，靠提高统一阈值拒绝它，必然连带拒绝这些正查询。把这个数量与中位数方案对照，可判断是否值得继续改阈值。

一个反例说明了共享误差的影响。设第 $j$ 路分数为 $s_j=u+b+e_j$，其中 $u$ 是有效信号，$b$ 是同一掩码引起的共同偏差。即使各路残差 $e_j$ 的平均值恰好为零，均值仍保留全部 $b$。若该偏差恰好抬高一组误报的排名，重新校准只改变截断点，无法纠正次序。

## 再检查竞争类别提供了什么

[Ansari 等，ICCV 2025，NegRefine，第 3.2 节](https://openaccess.thecvf.com/content/ICCV2025/papers/Ansari_NegRefine_Refining_Negative_Label-Based_Zero-Shot_OOD_Detection_ICCV_2025_paper.pdf#page=4) 在分布外检测中比较组合描述和单个负标签，处理同图同时匹配多个类别的情形。我们的对照固定词表。记 $d_j$ 为遮除前后对类别 $j$ 的相似度差。[R27](../../results/round27/i1_domain/design.json) 用 $d_c$ 减去其余十类的均值，共同偏移可抵消。[R28](../../results/round28/i1_rival/design.json) 用区域内各类成为语义次高类的频率加权，无合格对手时特征置零。若加权无法超过等权和单一对手，暂不把次高频率当作更可靠的混淆先验。两轮视觉路径不同，只做轮内配对。

## 最后检验迁移代价

[Xu 等，ICLR 2025，WR-CP，第 4.1 节式（13）](https://proceedings.iclr.cc/paper_files/paper/2025/file/283066055b0256ca8e3e0c8c96019357-Paper-Conference.pdf#page=6) 分析协变量变化和概念变化对保形覆盖误差的影响。该界不保证本项目在新域的误报率。[R20](round20_i1_wild.md) 比几何门控少报 3 次，正查询召回却下降 1.730 个百分点。R27 应固定源域系数与阈值，分列 SynPASS 十一类和 WildPASS 两类，在两域分别核对报警、正查询召回和全放基线。已观察过的目标域只能用于探索性检验。
