---
name: piers-eval
description: 在 CPU 上复算 PIERS 存档，核对样本、混淆矩阵、配对区间及室内外评测口径时使用。
---

# 复核评测

[R53 室内适配](../../../docs/research/round53_indoor.md)　用 `python -B scripts/paper/round53_verify.py verify` 复算五个检查点、四种输出和两次判决。按图对齐 104 个验证 ID 和真值摘要，先池化计数。主比较为 balanced 下 B400−C0，缺席报警取至少 16 个有效像素，缺席面积率包含更小的误报。原权重保留，未对 Area5 重评分。

[R52 冻结验证](../../../docs/research/round52_palmcity.md) · [R51 机制诊断](../../../docs/research/round51_diagnostics.md)　先用 `python -B scripts/paper/round52_intake.py verify` 核查验证集 84 对记录，再按报告复算预测、统计、近邻敏感性和图表。R51 重用旧样本。PalmCity 验证图保留全部，交通灯仅一图有真值，近邻对合并仅供敏感性分析。

[R50 机制分析](../../../docs/research/round50_memory.md)　先用 `python -B scripts/paper/round50_predict.py verify` 核对 176 张图的预测锁，再按报告执行其余 6 项 `verify`。R50 的跨域差按两域独立重采样，域内按图配对。独占计时只用了 12 张计时图各两次，不能把推理阶段多进程吞吐当成单图时延。

[R48–49](../../../docs/research/round48_49_cvrg.md)共用同一批 76 张测试图。先运行 `python -B scripts/paper/round48_49_predict.py verify` 核对联合预测锁，再以 `python -B scripts/paper/round48_49_score.py verify` 复算原生计数归档，`python -B scripts/paper/round48_49_checks.py verify` 独立复核主差值，`python -B scripts/paper/round48_49_cost.py verify` 复算独占成本。完整原始重计数用评分程序的 `recount`。使用原生像素中心回投，接缝左右各 104 列。保留图像级推断限制。

[R47 CVRG-Pano 接入](../../../docs/research/round47_cvrg.md)可在根目录运行 `python -B scripts/paper/round47_cvrg.py verify` 核对公开摘要、成员和计数。完整复查用 `python -B scripts/paper/round47_cvrg.py recheck`，需本地 CVRG-Pano 测试图、粗细标注、配对原图、颜色表和历史 500 张真实图。独立地点数未知。接入账本仅含标签和重复筛查，分割成绩另见 R48–49。

在仓库根目录按需运行。下列命令读取公开计数和计时记录，不启动模型。重新从预测与真值计数时，另查该轮评分脚本的输入要求。

```bash
python -B scripts/paper/round15_score.py verify
python -B scripts/paper/round16_score.py verify
```

1. 沿[室内](../../../docs/research/round15.md)或[室外](../../../docs/research/round16.md)协议找逐图计数。按唯一图像 ID 对齐各臂，检查分组、类别顺序、真值摘要和每类有效像素数。遇到差异先定位首张异常图，保留原档。
2. 混淆矩阵按行记真值、按列记预测。忽略无效标注，先跨图累加再算各类交并比，最后等权平均。两轮固定类别表中空并集按零计。复核接缝与内部矩阵之和等于全图。
3. 室内 SPAN8 的 373 张图按 68 个房间名分组，重名可能合并。室外 DensePASS 100 张与两组 SynPASS 80、86 张各自按图抽样。每次给各臂用相同抽样权重，重算差值，报告一万次配对重采样的 95% 区间和百分点变化。
4. 两轮视觉主表关闭 I1。另列文本查询的正负样本、误报阈值与召回，避免将查询级结果计入全图精度。
