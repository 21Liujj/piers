# I1 如何少报缺席类，同时保留真目标

**优先检验图像级排序。** 在 [R13 主实验](round13_i1.md) 的 index10、30% 目标、80 图面积校准下，复查八种局部决策，报警均为 57/231，逐图逐类也没有一次翻转。局部交换仍能改善掩码质量。若要进一步降低缺席类报警率，最有希望改变的是哪些查询能通过门控。

## 从六篇正式论文提取可证伪的假设

| 正式来源 | 原文方法 | 在 PIERS 的检验 |
|---|---|---|
| [Yeh 等，NeurIPS 2025，Conformal Risk Training](https://papers.neurips.cc/paper_files/paper/2025/hash/6559542f75b4452ebaaf82094c7defb7-Abstract-Conference.html) | 将风险控制纳入可微训练，覆盖含 CVaR 的风险族。 | 比较直接优化召回收益的排序与原双头估计，冻结后分别校准。另报单图同时误报两类以上的频率，检验少数图是否承担了大部分错误。 |
| [Braun 等，ICML 2026，Conditional Coverage Diagnostics](https://proceedings.mlr.press/v306/braun26c.html) | 利用分类器相对目标覆盖率的超额风险诊断局部偏差。 | 审计逐类报警分母及小目标召回。总体风险合格也可能掩盖部分场景失效。小样本先报原始计数，不声称条件覆盖保证。 |
| [Chen 等，ICCV 2025，FreeCP](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf) | 处理开放词表中缺席类别冗余与视觉语言歧义。 | 固定语义预测，比较直接按文本有无过滤、连续支持度排序与纯语义排序，记录各自误删的真类。 |
| [Qing 等，CVPR 2026，S2C2Seg](https://openaccess.thecvf.com/content/CVPR2026/papers/Qing_S2C2Seg_Semantic-Spatial_Consistency_and_Category_Optimization_for_Open-Vocabulary_Segmentation_CVPR_2026_paper.pdf) | 综合语义、空间和跨视图一致性选择类别，再融合全局与局部预测。 | 分离文本总面积、同位置重叠、扣除纬度先验的重叠。已有缓存只能检验其中部分机制。 |
| [Li 等，CVPR 2026，Cross-Modal Attention Calibration](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Cross-Modal_Attention_Calibration_for_LVLM_Hallucination_Mitigation_CVPR_2026_paper.pdf) | 扰动跨模态注意力对应的值向量，检验语言偏好和错误关联。 | 将文本掩码平移半圈，保持类别与逐行面积不变。若仍同样有效，定位证据的解释就会削弱。缺席类报警与生成式模型幻觉率口径不同。 |
| [Alexandridis 等，CVPR 2025，FRACAL](https://openaccess.thecvf.com/content/CVPR2025/papers/Alexandridis_Fractal_Calibration_for_Long-tailed_Object_Detection_CVPR_2025_paper.pdf) | 在长尾检测中结合标签频率与空间分布作后校准。 | 分开控制类别身份和空间集中度，消融预测区域的垂直分布、最大分块占比。小目标与低频类分别统计。 |

以上是研究动机与迁移假设。这里没有端到端复现六种方法，也没有把开放词表模型的性能外推到固定 11 类。

## 先量清误报的来源

复算 [R12 原始统计](../../results/round12/joint/counts.npz)，DensePASS100 共 869 个正查询、231 个负查询。按缓存类别编号 0 至 10，负例数依次为 **2、14、0、45、41、0、70、39、2、17、1**。无负例的类无法估计误报率。原面积达 16 的负例有 119 个，剔除无效像素后仍有 118 个。对这批未编辑预测，即使事先知道哪些像素无效，也只能排除其中 1 个报警。五折各自的 40 图拟合集只有 45 至 50 个可报警负例，宜共享回归系数，限制逐类自由参数。

对每个原面积达标的查询，汇总它作为原类或挑战类参与的所有候选像素。记正确位置的同类文本支持总数为 $S$，文本平移 1024 像素后的支持为 $S_\pi$。两者都使用原始计数，包括未标注像素。

| index10 查询 | $S>S_\pi$ | $S=S_\pi$ | $S<S_\pi$ | 合计 |
|---|---:|---:|---:|---:|
| 正类 | 582 | 64 | 190 | 836 |
| 缺席类 | 48 | 46 | 25 | 119 |

硬性要求对齐优于移位，会挡住 254 个原本面积达标的正查询。这个数字是受影响的查询数，具体召回损失还取决于其真阳性像素。面积和类别构成也会影响上表，故仅凭频数无法认定文本带来独立增益。

## 模型推导与验证

**几何零假设。** 对语义掩码 $M$ 和文本掩码 $T$，设各行面积为 $m_y,t_y$，图宽 $W$。若文本相对语义的水平相位 $U$ 在整圈等概率，重叠 $H(U)=\sum_{y,x}M_{yx}T_{y,(x+U)\bmod W}$ 满足

$$
\mathbb E_U H(U)=\sum_{y,x}M_{yx}t_y/W=\sum_y m_y t_y/W .
$$

这是平移群的精确平均，无需假设像素独立。用 $[H(0)-\mathbb E_U H(U)]/\max(1,\sum_y m_y)$ 作为共享特征，可剥离“两个分支都倾向在同一高度预测”的重叠。用 $H(W/2)$ 替换 $H(0)$ 得同维对照。单次移位可能仍命中重复物体，不能当成独立样本或精确的零分布。上表只覆盖候选边界，完整掩码需用[空间特征提取器](../../scripts/paper/round13_i1_spatial_extract.py)另算。

**直接估计保留价值。** 仅考虑原面积达标查询，令 $Y$ 表示类别存在，$R$ 表示交换前的真阳性像素占该类真值的比例，缺席时取零。保留决策 $h$ 的预期收益为 $\mathbb E[hYR]$，报警代价上界为 $\mathbb E[h(1-Y)]$。对后者加拉格朗日乘子 $\lambda>0$，最优规则是当 $\mathbb E[YR\mid X]>\lambda P(Y=0\mid X)$ 时保留。可在拟合折直接最小化

$$
\ell(s)=YR\log(1+e^{-s})+(1-Y)\log(1+e^s).
$$

令条件期望的一阶导数为零，在两侧期望均为正时得到

$$
s^*(X)=\log\frac{\mathbb E[YR\mid X]}{P(Y=0\mid X)}
=\operatorname{logit}P(Y=1\mid X)+\log\mathbb E[R\mid Y=1,X].
$$

总体解与 [R10 双头](../../scripts/paper/round10_presence.py)相同。单头的可检验价值在有限样本估计误差，新增的机制假设在于空间对齐能否提供额外信息。正则化防止无负例类别系数发散。双方均过门才可交换，故该推导只描述交换前收益，最终需重算交换后的真实指标。

**建议对照。** 沿用每折 40 图拟合、40 图独立校准、20 图测试。先固定双头和局部动作，依次比较纯语义、加文本面积、再加对齐残差及其半圈移位对照。另在相同输入和拟合样本上换单头。校准仅按 [R13 整图超额报警约束](round13_i1.md)确定阈值。每个目标分别报告误报数、正查询平均召回、门控掩码 IoU 与原生 13 类 mIoU。相同目标不保证实测误报相同。每少 1 个报警相当于 0.433 个百分点。

把“保召回”写成可否证的判据时，应先约定可接受的下降幅度 $\delta$。例如探索性设 $\delta=0.5$ 个百分点，用同一组整图配对重采样，要求相对强语义对照的误报差上界低于零且召回差下界高于 $-\delta$。若要求严格无损，取 $\delta=0$。开发集已经反复查看，三条推理路径共享图像，最终确认需要独立场景并冻结唯一主比较。

## 复算上述计数

在仓库根目录以 Python 运行下列代码。标签只用于划分正负样本和验证报警，支持特征只取直方图行和。

```python
import sys
sys.path.insert(0, "scripts/paper")
from round13_i1 import np, load, OUT, ROUTES, CAPS, GATES, C, STRIDE

_, fold, _, _, native, area, off, delta, hist = load()
j = ROUTES.index("index10") * 100
q = slice(j, j + 100)
neg = native[q].sum(2)[:, :C] == 0
ok = area[q] >= 16
print(neg.sum(0), (neg & ok).sum(), (neg & (native[q].sum(1)[:, :C] >= 16)).sum())
print([(neg & ok)[np.isin((fold-k) % 5, [3, 4])].sum() for k in range(5)])
e = off[j:j+101]
owner = np.repeat(np.arange(100), np.diff(e))
sig = np.concatenate([np.cumsum(delta[a:b])-1 for a,b in zip(e,e[1:])]) // STRIDE
d, c = np.divmod(sig // 800, C)
raw = hist[e[0]:e[-1]].sum(1)
def count(cls, value):
    return np.bincount(owner*C+cls, weights=value, minlength=100*C).reshape(100,C)
def support(bits):
    return count(d, raw*(bits % 2)) + count(c, raw*(bits // 2))
z = support((sig//8) % 4) - support((sig//2) % 4)
for group in (~neg, neg):
    print([(ok & group & b).sum() for b in (z > 0, z == 0, z < 0)])
with np.load(OUT/"index10.npz") as f:
    a = f["30_area80"]
    g = f["gates"][CAPS.index(30), GATES.index("area80")]
    alarms = g[:,None,:] & (a[:,:,1,:C] == 0) & (a[:,:,2,:C] >= 16)
    print(alarms.sum((0,2)), (alarms != alarms[:,:1]).sum())
```
