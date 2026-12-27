# I1　师生分流的已有理论与预算保证

风险校准、按需调用大模型、留一比较均有先例。这里要解释的是，给定冻结的学生分数 $S$ 和教师分数 $T$，**哪一类分流规则可以共用一个报警阈值，收紧上界又会失去哪部分自由度**。

## 五项正式工作与重合范围

| 直接出处 | 已有做法 | 本项目的具体区别 |
|---|---|---|
| [Jazbec 等，NeurIPS 2024，Fast yet Safe，§3.1–3.3](https://papers.nips.cc/paper_files/paper/2024/file/ea5a63f7ddb82e58623693fd1f4933f7-Paper-Conference.pdf#page=4) | 校准提前退出阈值，区分相对完整网络的性能差和输出一致性。 | [R34](round34_i1_defer.md) 每图取合格查询的最大师生绝对分差，按 40 图第 37 秩划定分流带。可交换时，新图任一门控与教师不一致的概率至多 $4/41$。即使完全一致，教师仍可能误报。 |
| [Overman 与 Bayati，NeurIPS 2025，Conformal Arbitrage，§4.2–4.3、算法 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/65a655c5a267f678fd3e897e4137ef53-Paper-Conference.pdf#page=5) | 校准主模型的候选动作分差，候选不唯一时调用第二模型。 | R34 检查单个类别分数离放行阈值的距离。R36 允许一幅图内多个类别争用有限调用次数，未选中的类别可沿用学生决定。 |
| [Angelopoulos 等，ICLR 2024，Conformal Risk Control，定理 1、推论 1](https://proceedings.iclr.cc/paper_files/paper/2024/file/f3549ef9b5ff520a7e41ff3cc306ab2b-Paper-Conference.pdf#page=3) | 对可交换、单调、右连续且有上界的损失控制期望，亦可先构造保守的单调上界。 | [R36](../../results/round36/i1_envelope/design.json) 在固定阈值下对两端点取逐查询最大值。上界沿所有可选分支成立，故切换预算无需分别校准。 |
| [Wang 等，ICML 2026，LEC，正式论文与摘要](https://proceedings.mlr.press/v306/wang26a.html) | 用错误放行数与总放行数的期望比衡量放行后的错误风险，扩展到双模型分流。 | 我们的分母是缺席查询总数。放行错误占比和缺席类报警率回答不同问题，二者不能互换。 |
| [Lee 与 Zhang，ICLR 2025，Leave-One-Out Stable Conformal Prediction，§3.1、算法 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/297fe652867e4897e9f1fe1cd715de19-Paper-Conference.pdf#page=3) | 用增删样本引起的模型分数稳定性界修正预测区间。 | [R37](../../results/round37/i1_sandwich/design.json) 固定两套模型。留一改变的是校准样本的残差次序，无需假定拟合算法稳定。 |

## 哪些结论可以保留

设一图有 $M$ 个缺席查询，$A$ 个被放行且达到面积门槛。R36 用 $U=\max(S,T)$ 校准整图损失 $A_U-0.2M$。在共同阈值和相同资格条件下，任意二选一规则都有 $A\le A_U$。冻结模型且校准图与新图可交换时，得到 $\mathbb E[A]\le0.2\,\mathbb E[M]$。该期望包含校准集的随机性，不保证逐图、逐类、给定预算子群或跨域报警率，也不保证召回或调用成本最优。

[R37 的留一核验](../../scripts/paper/round37_i1_sandwich.py)用 41 图第 37 小残差 $q_*$ 作证明参照。删去任意图 $i$ 后，$q_{36}^{(-i)}\le q_*\le q_{37}^{(-i)}$。因 $\max(T,S-q)$ 随 $q$ 不增，校准用较小半径，部署用较大半径，可从两侧比较同一参照上界。代价是带内未获预算者须拒答或另证上界。例如阈值为 0，半径为 1，$S=0.5,T=-1$ 时，上界仅为 $-0.5$，沿用学生却会放行。故不能沿用 R36 的任意回退结论。开发集复算可核验这些不等式，不能证明独立场景收益或首创性。

**预印本版本说明**　[LEC 作者稿 v3，§3.3、定理 3.2](https://arxiv.org/pdf/2512.01556v3#page=5)给出双阈值可行集与分流细节，与上表 ICML 论文计为同一项。
