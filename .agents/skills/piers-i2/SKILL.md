---
name: piers-i2
description: 在 PIERS 中核查或复算 I2 稀疏记忆检索、位置编码、历史向量预算及室内外时延和显存对照。
---

# I2 稀疏记忆

[R52 冻结验证](../../../docs/research/round52_palmcity.md) · [R51 机制诊断](../../../docs/research/round51_diagnostics.md)　`python -B scripts/paper/round51_audit.py verify` 检查分层计数、覆盖和联合判据。双路径使用两套历史，成本单列。PalmCity 仅测试原稀疏实现，`111−101` 全图 mIoU −0.763 [−1.018, −0.354] 个百分点，不能移用旧域的分块收益。

[R50 机制分析](../../../docs/research/round50_memory.md)　用 `python -B scripts/paper/round50_score.py verify` 和 `python -B scripts/paper/round50_decompose.py verify` 复查全量位置锚点、同额分块与条件混淆。无文本的 CVRG-Pano 分块增益为 +1.084 个百分点，仍需区分覆盖和入选内容。完整文本的成本用 `python -B scripts/paper/round50_cost.py verify`。报警增加，冻结默认值不变。

[R49 外部验证](../../../docs/research/round48_49_cvrg.md)固定文本与环形布局，`111−101` 稀疏化的全图 mIoU 差为 −1.021 [−1.491, −0.587] 个百分点，接缝和内部均有损失。计时见[独占记录](../../../results/round48_49/cvrg/cost/metrics.json)。勿只用源域加速概括迁移结果。

[R44 联合实测](../../../docs/research/round44_joint.md)在线性与环形两组均使用 `s12` 的索引复用和原坐标编码。固定四组三窗，`111−101` 在带文本的环形路径节省 49.07 ms，DensePASS100 mIoU 差 −0.018 个百分点、区间含零。不能用旧 `s18` 代替同窗稀疏对照。

从[室外四臂入口](../../../scripts/paper/round16_visual.py)的 `Outdoor(arm)` 查实际配置，用 `trace(arm)` 核对每次注意力的历史长度。关闭 I1 与校准，固定窗口数比较稀疏与稠密。

- 18 窗用 `d18` 对照 `s18`。后者启用 `i2` 和 `class_aware`，每历史窗从 4096 个位置取 128 个，优先给伪类别 3、4、6、7 合计最多 19 个名额，再按不确定性补齐。
- 12 窗用 `d12` 对照 `s12`。后者还复用选择索引并恢复原始旋转坐标。两种稀疏路径累计分别读取 9216、1536 个向量。勿与旧版半精度后验取最大值的结果直接相减。
- [室内析因](../../../docs/research/round13_factor.md)固定 12 窗，每历史窗 64 个键，累计 768 个。比较 `raw` 下 `c4_index` 与 `c4` 隔离坐标作用，按房间名组重采样。
- [R25 空间覆盖](../../../docs/research/round25.md)固定室外 `s12` 预算。比较 `context` 和 `edge` 区分空块补点偏好，不能用相对 `s12` 的差值代替。复算 `python -B scripts/paper/round25_score.py verify`。

累计量等于每窗保留数乘各独立序列历史窗对数之和，每条长为 $n$ 的序列贡献 $n(n-1)/2$ 对。向量数不代表显存读写字节或参数量。查[室外实测](../../../docs/research/round16.md)时分报延迟和峰值，两套稀疏路径均提速但峰值上升。计时用十二张图各重复两次，区分图像数与观测次数。仓库根目录用 CPU 复算存档。

```bash
python -B scripts/paper/round16_score.py verify
python -B scripts/paper/round13_factor_score.py verify
```
