---
name: piers-i3
description: 在 PIERS 中核查或复算 I3 圆周观测，区分室外 18 窗后的风险补看、低预算 12 窗布局及室内 C2/C4 方向对照。
---

# I3 圆周观测

[R52 冻结验证](../../../docs/research/round52_palmcity.md) · [R51 机制诊断](../../../docs/research/round51_diagnostics.md)　`python -B scripts/paper/round51_i3.py verify` 复算组内逆序与相位交互。PalmCity 的 `111−110` 接缝 +1.854 [−0.233, +3.386]，另报四条件平均主效应。交通灯只在一张图出现，不从该类推断普遍效果。

[R50 机制分析](../../../docs/research/round50_memory.md)　用 `python -B scripts/paper/round50_i3.py verify` 复算全图并集下的区域贡献。CVRG-Pano 的接缝增益比内部高 2.017 个百分点，主要集中在交通灯和围栏。保留原 13 类口径。融合权重和可见历史同时变化，尚需单独控制。

[R49 外部验证](../../../docs/research/round48_49_cvrg.md)同为 12 窗，固定稀疏记忆与文本的 `111−110` 在 CVRG-Pano 的接缝 mIoU 提高 2.289 [0.518, 3.531] 个百分点，内部区间含零。两路径均保留周期预处理，差别包括重叠重分配。

先区分追加观测和重排窗口。两条路径都关闭 I1，分别复算。

[R44 联合实测](../../../docs/research/round44_joint.md)另设 I1 开关。线性与环形都用 12 窗、周期预处理与相同融合，`111−110` 在两组 SynPASS 接缝分别 +3.572、+2.984 个百分点，DensePASS100 接缝区间含零。旧 `d18` 和其 R38 校正版只作系统参照。

[R25 对齐接缝](../../../docs/research/round25.md)在 `s12` 上整体移动扫描起点，未增加观测。`center` 和 `first` 分别将末组第二窗和第一窗居中，不能当作追加补看计时。复算 `python -B scripts/paper/round25_score.py verify`。

- [原方案](../../../scripts/paper/round16_extra.py)固定 I2 的正反各九窗预测，`strategy="adaptive"`，补看预算 0、1、2 对应 `s18/s19/s20`。用基础预测的熵和前两类概率差评估左右各 128 列，在五个起点中贪心选宽 512 的跨缝窗。第二窗折减已覆盖风险，不读取第一窗的预测反馈。实际跑 20 窗，单窗结果复用首窗并核对独立选址。主报[全图 13 类配对增量](../../../docs/research/round16_extra.md) `s20−s18`，另报第二窗边际效果。
- [低预算入口](../../../scripts/paper/round16_visual.py)的 `d12/s12` 直接跑四组三窗，每组重置记忆。四分之一周平移在确定性计算下置换组，不能外推至任意角度。`s12−s18` 还包含插值、记忆位置与融合差异。12 窗加速比不可套给 19、20 窗。[室内同预算](../../../docs/research/round13_factor.md)用 `c4−c2` 检验扫描方向，区分全图和接缝。

核对室外三组区间时，DensePASS 百图按图重采样，SynPASS 的 80、86 图分开按地点重采样。沿用开发集，勿写成独立外部验证。先冻结预测，再读标签。在仓库根目录用 CPU 复核。

```bash
python -B scripts/paper/round16_extra_score.py verify
python -B scripts/paper/round16_score.py verify
```
