---
name: piers-i1
description: 研究 PIERS 语义与文本协同、条件误报、双头门控、CLIP 遮除、局部像素交换及跨域迁移时使用。
---

# I1 判决与证据

[R52 冻结验证](../../../docs/research/round52_palmcity.md) · [R51 机制诊断](../../../docs/research/round51_diagnostics.md)　`python -B scripts/paper/round51_harm.py verify` 核对大区域从对变错的实测值与理论界限。PalmCity 的完整文本召回提高 0.293 点，新增报警 7 次。40 视图按需相对均匀的召回差区间含零。区分净面积和单向风险。

[R50 机制分析](../../../docs/research/round50_memory.md)　用 `python -B scripts/paper/round50_i1.py verify` 核对 40 视图按需减均匀。正查询召回差 +0.265，前 11 类按像素计权为 −0.028 个百分点。评估缺席类别时相对无文本同时列出新增、撤回及误报面积。完整文本净少 3 次报警，误报面积增加 57,166 像素。

[R48–49 外部验证](../../../docs/research/round48_49_cvrg.md)在 CVRG-Pano 上使用冻结全源头。R48 的 `active−uniform` 召回 +0.265 [0.112, 0.433] 个百分点，正确像素少 28,810。相对无文本，按需与完整文本各新增 1 次围栏报警。区分原规范支持与原生有效预测，分开报告新增及撤回。R49 的 160 视图错词对照与 R48 的 40 视图错词对照不能互换。

整理像素纠错理论先查 [R42–46 综合稿](../../../docs/research/round42_46_theory.md)。区分像素改写名额与文本视图预算；R42–43 是离线干预，R45–46 是观测与写回策略。类别对放行率与真值收益的协方差只能事后计算，不是在线请求依据。与下方两阶段查询门控分开引用。

[R46 选择性传播](../../../docs/research/round46_propagation.md)固定 R45 的 40 个视图及选区内结果。区分对 `active` 的净正确与召回、对 `active_spread` 的误改降幅，以及同额选址对照。水平插值稳定不是真值保证。正式复算 `python -B scripts/paper/round46_score.py verify`、`python -B scripts/paper/round46_cost.py verify`；事后分析另用 `python -B scripts/paper/round46_attribution.py verify`。

[R45 按需文本](../../../docs/research/round45_demand.md)先用 `011` 后验选区，再实际编码 40 个视图，仅在每带已观测的 8 格内标准化。不要用完整网格归一化后遮盖，勿将 `full_active` 作为低成本策略。主对照为 `active−uniform` 全部正查询召回，另报相对 `full` 的损失与开销。`python -B scripts/paper/round45_score.py verify` 与 `python -B scripts/paper/round45_cost.py verify`。

[R44 联合系统](../../../docs/research/round44_joint.md)用 R37 折外头与 R38 保护。每条视觉路径独立计算原始支持，不共享 `d18` 的准入表。`python -B scripts/paper/round44_joint.py verify` 只校验无标签试通归档；`python -B scripts/paper/round44_support.py verify` 复算历史准入，不是精度评分。

全量结果用 `python -B scripts/paper/round44_score.py verify`，在线成本用 `python -B scripts/paper/round44_cost.py verify`。`frozen` 是预设主表；`online` 对单图 CLIP 的批量差异独立复验。区分 `111−011` 的文本增量、`111−000` 的等窗主检验和 `111−D18` 的系统风险，不得混用三组报警数。

R25–40 两条研究线的编号重合。按脚本名及结果子目录定位，禁止混合门控与像素指标。

## 两阶段门控

先看[统一理论](../../../docs/research/i1_theory.md)与[实验总表](../../../docs/research/round26_40.md)。从仓库根目录复算相关对照，CPU 只需 Python 和 NumPy。

```bash
python -B scripts/paper/round37_i1_sandwich.py verify
python -B scripts/paper/round38_i1_counterexample.py verify
python -B scripts/paper/round40_i1_pairing.py verify
```

[按需复核](../../../docs/research/round35_i1_lazy.md)按折读取评测包。R36 可回退学生，R37 带内超额须拒绝。区分误报数期望与缺席数期望之比、逐图误报率、教师分歧概率。禁止用请求行数推断 GPU 加速。

## 像素纠错与共同基线

R35 校准和 R37 折外拟合的完整复算需要授权样本，见[复核入口](../../../docs/research/i1_focus_20261229.md#复核入口)。

在根目录先复算相关对照。R29–33 使用项目环境的 NumPy、Pillow 和 SciPy，单线程 BLAS。其余轮次见[实验索引](../../../docs/research/round17_24.md)。

```bash
python -B scripts/paper/round18_i1_clip.py verify
python -B scripts/paper/round19_i1_domain.py verify
python -B scripts/paper/round26_i1_queries.py verify
python -B scripts/paper/round27_i1_local.py verify
python -B scripts/paper/round27_abstain.py verify
python -B scripts/paper/round28_i1_grid.py verify
python -B scripts/paper/round28_grid_pair.py verify
python -B scripts/paper/round29_i1_proposals.py verify
python -B scripts/paper/round30_i1_fusion.py verify
python -B scripts/paper/round31_i1_blindspot.py verify
python -B scripts/paper/round32_review_score.py verify
python -B scripts/paper/round33_i1_context.py verify
python -B scripts/paper/round34_sam_score.py verify
python -B scripts/paper/round35_calibration.py verify
python -B scripts/paper/round35_dense_score.py verify
python -B scripts/paper/round36_residual_score.py verify
python -B scripts/paper/round37_oof.py verify
python -B scripts/paper/round38_guard.py verify
python -B scripts/paper/i1_support_check.py
python -B scripts/paper/round39_score.py verify
python -B scripts/paper/round40_score.py verify
python -B scripts/paper/round41_location.py verify
python -B scripts/paper/round42_allocation.py verify
python -B scripts/paper/round43_prefix.py check
python -B scripts/paper/round43_prefix.py verify
```

- [R39–43](../../../docs/research/round39_43.md) 同地点换帧不能扩大独立样本数。R40 按有向类别对固定名额，主分母仅受支持正查询；R41 固定原决策名额，R42 按图固定总量并交叉分配和选址，R43 对整数预算精确平均，仅用于可加收益。不要将 TT 减 SS 解释为相对不改的收益，也不要从平均计数推算平均 mIoU 或报警。
- [R37–38 与相关工作](../../../docs/research/i1_focus_20261229.md) 使用 DensePASS100 五折折外计数，分开报告 11 类正查询召回、缺席报警和 13 类 mIoU。R38 只限制规范网格上低支持类的转入，不能保证未知有效区不新增报警，不能恢复原本完全缺失的类别。
- [R34–36](../../../docs/research/round34_36.md) 区分原模型 `d18`、仿射语义头和文本联合结果。R35 文本增量不等于相对原模型的增量。R36 用相同非零系数比较错配和半圈，同时核对 13 类全图与 11 类查询报警。
- [R29–33](../../../docs/research/round29_33.md) 分开报告三类复核与全图、零支持格条件命中与全部提名、单次定位与真阳性恢复。R29 等请求数，R30 等类别面积，R33 的缓存全景与放大视图不同成本。DensePASS40 与两组 SynPASS 均为历史开发数据。
- [R28](../../../docs/research/round28.md) 固定 RGB 网格先独立提名，再按原生漏分像素计覆盖。每词单格面积 3.125%，事后双格 6.25%。不要将按类覆盖写成分割召回；局部写回仍受 R27 候选与名额约束。顶部恒分先核实原始 RGB 重复，不删图。
- [R27](../../../docs/research/round27.md) 固定 `d18`，11 类局部交换，按图和有向类别对匹配原图编辑量，按原生有效像素评分。主实验强制一半；探索性补测允许拒改，单列真值上限。勿按 R26 整类查询误报解读。
- [R26](../../../docs/research/round26.md) 保留 d18，扩为 13 类查询，源域 103 个校准负查询、10 个名额。WildPASS 行人和合并车辆单列，注意跨域两轮车定义，9 条共同误报只指四类有效区。不要用 R19 的 11 类门槛或把错配中位数当成门控。
- [DensePASS](../../../docs/research/round18_i1_clip.md) 固定 index10 和宏 IoU 局部动作。按图分折，40 拟合、40 校准、20 检验。保留零召回与未放行项。检查相对纯语义 31 维、原双头 32 维的增量及六划分敏感性。
- [迁移](../../../docs/research/round19_i1_domain.md)用 d18 几何门控，DensePASS 60 拟合、40 校准，系数阈值锁定后评估目标域。另报全放与[真实域共享两类](../../../docs/research/round20_i1_wild.md)，不能与上面的 11 类直接比较。
- 查[特征提取](../../../scripts/paper/round18_clip_extract.py)、[校准](../../../scripts/paper/round13_i1.py)和对应轮次评分脚本。产品路径另查 [text](../../../src/piers_ljj/text/) 与 [collaboration](../../../src/piers_ljj/collaboration/)。区分门控掩码 IoU、全图 13 类 mIoU 和误报像素。
