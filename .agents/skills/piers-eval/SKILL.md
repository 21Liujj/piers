---
name: piers-eval
description: 在 CPU 上复算 PIERS 存档，核对样本、混淆矩阵、配对区间及室内外评测口径时使用。
---

# 复核评测

[R47 CVRG-Pano 接入](../../../docs/research/round47_cvrg.md)可在根目录运行 `python -B scripts/paper/round47_cvrg.py verify` 核对公开摘要、成员和计数。完整复查用 `python -B scripts/paper/round47_cvrg.py recheck`，需本地 CVRG-Pano 测试图、粗细标注、配对原图、颜色表和历史 500 张真实图。独立地点数未知。后续先固定迁移与消融方案，冻结预测后再按原生有效像素评分。

在仓库根目录按需运行。下列命令读取公开计数和计时记录，不启动模型。重新从预测与真值计数时，另查该轮评分脚本的输入要求。

```bash
python -B scripts/paper/round15_score.py verify
python -B scripts/paper/round16_score.py verify
```

1. 沿[室内](../../../docs/research/round15.md)或[室外](../../../docs/research/round16.md)协议找逐图计数。按唯一图像 ID 对齐各臂，检查分组、类别顺序、真值摘要和每类有效像素数。遇到差异先定位首张异常图，保留原档。
2. 混淆矩阵按行记真值、按列记预测。忽略无效标注，先跨图累加再算各类交并比，最后等权平均。两轮固定类别表中空并集按零计。复核接缝与内部矩阵之和等于全图。
3. 室内 SPAN8 的 373 张图按 68 个房间名分组，重名可能合并。室外 DensePASS 100 张与两组 SynPASS 80、86 张各自按图抽样。每次给各臂用相同抽样权重，重算差值，报告一万次配对重采样的 95% 区间和百分点变化。
4. 两轮视觉主表关闭 I1。另列文本查询的正负样本、误报阈值与召回，避免将查询级结果计入全图精度。
