---
name: piers-i1
description: 研究 PIERS 语义与文本协同、条件误报、双头门控、CLIP 遮除、局部像素交换及跨域迁移时使用。
---

# I1 判决与证据

先看[统一理论](../../../docs/research/i1_theory.md)与[实验总表](../../../docs/research/round26_40.md)。从仓库根目录复算相关对照，CPU 只需 Python 和 NumPy。

```bash
python -B scripts/paper/round37_i1_sandwich.py verify
python -B scripts/paper/round38_i1_counterexample.py verify
python -B scripts/paper/round40_i1_pairing.py verify
```

- [按需复核](../../../docs/research/round35_i1_lazy.md)按折读取评测包。R36 可回退学生，R37 带内超额须拒绝。区分误报数期望与缺席数期望之比、逐图误报率、教师分歧概率。禁止用请求行数推断 GPU 加速。
- [DensePASS](../../../docs/research/round18_i1_clip.md) 固定 index10 和宏 IoU 局部动作。按图分折，40 拟合、40 校准、20 检验。保留零召回与未放行项。检查相对纯语义 31 维、原双头 32 维的增量及六划分敏感性。
- [迁移](../../../docs/research/round19_i1_domain.md)用 d18 几何门控，DensePASS 60 拟合、40 校准，系数阈值锁定后评估目标域。另报全放与[真实域共享两类](../../../docs/research/round20_i1_wild.md)，不能与上面的 11 类直接比较。
- 查[特征提取](../../../scripts/paper/round18_clip_extract.py)、[校准](../../../scripts/paper/round13_i1.py)和对应轮次评分脚本。产品路径另查 [text](../../../src/piers_ljj/text/) 与 [collaboration](../../../src/piers_ljj/collaboration/)。区分门控掩码 IoU、全图 13 类 mIoU 和误报像素。
