# PIERS · 文本与语义协同的全景图像分割

**简体中文** · [English](README.en.md)

[AI 接手入口](AGENTS.md) · [当前进度](docs/research/HANDOFF.md) · [分模块技能](.agents/skills/)

### 研究进展 · 2026-12-31 · R53

**[R53 · 室内短周期微调](docs/research/round53_indoor.md)** · [逐类结果](results/round53/tables/val.csv) · [CPU 复算](docs/research/round53_reproduce.md)　保留原室内权重。关闭 I1，在 SPAN8 的 104 张验证图上采用类别平衡校准，原模型 mIoU 为 57.376%。普通与加权交叉熵分别续训 400 步后为 56.722% 和 56.312%。加权组沙发、窗户的缺席误报面积率都上升，未进入 Area5 复核。历史联合系统主表保持不变。

### 外部验证与机制诊断 · 2026-12-29 · R51–52

**[R52 · PalmCity 冻结验证](docs/research/round52_palmcity.md)** · [两套外部数据对照图](results/round52/transfer.svg)　全量 84 张验证图，12 条冻结路径。固定 12 窗时，全开相对全关的 mIoU 从 56.013% 降至 55.198%，差为 **−0.815** [−1.310, −0.020] 个百分点。单独打开 I1 的正查询召回提高 0.293 点，缺席报警新增 7、撤回 1。I2 全图 mIoU 损失 0.763 点，I3 接缝 mIoU 提高 1.854 点且区间跨零。三个条件差分别固定另外两项开启。区间按图像配对，独立地点数未知。

**[R51 · 机制与代价](docs/research/round51_diagnostics.md)**　在已有 DensePASS100 和 CVRG-Pano 上拆分空间覆盖、熵排序与类别保护。双路径检查抑制了新增报警，缺席误报面积仍有增加。没有候选通过全部判据，冻结实现保持不变。

### R50 · 稀疏记忆跨域诊断

**[稀疏记忆跨域诊断](docs/research/round50_memory.md)** · [结果图](results/round50/diagnostics.svg)　复用 DensePASS100 和 CVRG-Pano 76 张图做探索性干预。关闭文本时，固定每历史窗 128 个位置，分块选点相对原策略在 CVRG-Pano 上提高 **1.084** 个 mIoU 百分点，95% 区间 [+0.609, +1.589]，在 DensePASS100 上为 −0.182 [−0.575, +0.409]。开启完整文本后，CVRG-Pano 提高 0.916 点，缺席报警从 98 增至 106。A800 独占计时每图缩短 15.35 毫秒，能耗接近。三项默认方案保持冻结。

### R48–49 · 外部验证

**[CVRG-Pano 外部评测](docs/research/round48_49_cvrg.md)**　同一批 76 张图，独立地点数未知。R48 同为 40 个 CLIP 视图，按需相对均匀的正查询召回提高 **0.265 个百分点**，95% 区间 [0.112, 0.433]，但比无文本新增 1 次缺席报警。R49 完整系统相对同窗基线的 13 类 mIoU 变化 **−0.365 个百分点** [−0.951, +0.281]，主检验未通过。带文本时，固定环形布局改用稀疏记忆损失 1.021 个百分点，固定稀疏记忆改用环形布局提高 0.431 个百分点。[配对结果图](results/round48_49/cvrg/contrasts.svg)

### R47 · 数据核查与早期证据

[R47 外部数据核查](docs/research/round47_cvrg.md)完成 76 张图配对，13 类均有有效像素，细类归并与官方粗标注逐像素一致。

**[R42–46 理论框架：类别竞争、预算分配与选择性校正](docs/research/round42_46_theory.md)**　从同一个类别分差解释观测前的可翻转范围、观测后的类别竞争和外推时的拒绝条件。含导师讨论摘要、命题与证明、反例和实验依据。

[40 视图选择性传播](docs/research/round46_propagation.md)：DensePASS100 上，放行 30.42% 的选区外提案，相对全部传播减少 74.78% 的选区外误改。相对只改选区，净多分对 20,253 个像素，但正查询召回仅提高 0.0253 个百分点，95% 区间 [−0.0236, +0.0695]，未通过主检验。未确认同额选址优势，不替换原方案。

[按视觉不确定性请求 40 个文本视图](docs/research/round45_demand.md)：DensePASS100 上，按需选区相对同预算均匀取样的正查询召回提高 0.300 个百分点，95% 区间 [0.125, 0.516]；两组 SynPASS 的区间含零。与完整 160 视图同轮比较，平均耗时 744.03→687.34 ms，GPU 能耗降低 10.72%，峰值显存不变，但 DensePASS100 召回下降 0.426 个百分点。保留完整方案。

[三模块联合系统与八组消融实测](docs/research/round44_joint.md)：266 图已复算。DensePASS100 完整系统 mIoU 60.531%，相对 12 窗基线 +0.340 个百分点，95% 区间 [−0.521, +0.967]，未通过主检验。固定稀疏环形路径，加文本后正查询召回提高 0.856 个百分点，报警 120→117。独占 A800 含在线 CLIP，完整系统对原 18 窗加速 1.68 倍、GPU 单图能耗下降 43.01%，但峰值已分配显存上升 51.29%，DensePASS100 报警从原 18 窗的 101 增到 117。

| 研究问题 | 当前证据 | 复算与边界 |
|---|---|---|
| I1：文本如何帮助纠错？ | DensePASS100 五折折外，R38 正查询召回提高 0.580 个百分点，13 类 mIoU 从 60.295% 到 60.511%，差值区间含零。等额对照中，类别对间分配对召回的贡献大于类对内选址。 | [方法与理论](docs/research/i1_focus_20261229.md) · [R39–43 机制检验与换帧反例](docs/research/round39_43.md) |
| I2：哪些历史值得读取？ | 稀疏选择、原坐标旋转编码和索引复用减少历史读取量。固定 18 窗，室内全图 mIoU 从 37.645% 到 42.554%，室外 DensePASS100 从 60.295% 到 60.196%。 | [稀疏记忆推导](docs/research/round14_i2_theory.md) · [同预算对照](docs/research/i2_i3_summary.md) |
| I3：有限窗口如何覆盖全景？ | 环形跨缝观测改善部分接缝指标。I2 与 I3 联合的 12 窗路径相对稠密 18 窗，室内、室外分别加速 2.49 倍与 3.64 倍。室外三组全图 mIoU 差值区间均含零。 | [圆周覆盖推导](docs/research/round14_i3_theory.md) · [室内](docs/research/round15.md) · [室外](docs/research/round16.md) |

表中 I2、I3 计时关闭 I1。以上不是三模块联合结果。独立真实地点验证仍待完成。[实验归档](results/README.md)

R25–40 有两条并行研究线：[两阶段门控](docs/research/round26_40.md)研究何时追加查询，[像素纠错](docs/research/round39_43.md)研究把改动分给哪些类别和位置。引用时请同时注明研究线和轮次。

<details>
<summary>逐轮研究记录与复算链接（截至 R43）</summary>

**两阶段门控 · R25–40**

> **第 26–40 轮 · [I1 两阶段决策模型](docs/research/i1_theory.md)**　[实验总表](docs/research/round26_40.md) · [相邻秩证明](docs/research/round37_i1_sandwich.md) · [同秩反例](docs/research/round38_i1_counterexample.md)。DensePASS100 主划分离线回放中，追加特征请求从 955 项降至 60 项，与完整教师的门控一致。仍需在线测量 GPU 开销。

> **第 25 轮 · [二值门控的限制](docs/research/round25_i1_consensus.md)**　15 种策略、6 种划分下，原有 13 项持续误报中的 10 项与 591 项正查询均被一致放行。只凭这些二值决定无法区分两组。多数票在 6 种划分中有 2 次同时少报且保住召回。

**全景观测与像素纠错 · R25–43**

> **第三十九至四十三轮 · I1 纠错机会如何分配**　[换帧、同额对照与全预算推导](docs/research/round39_43.md)。DensePASS100 固定每图改动量，联合相对语义的正查询召回增量为 0.455 个百分点，类别对间分配项为 0.405、类对内选址项为 0.050。两组 SynPASS 的分配项也更大。属于机制分析，不代表全图精度普遍提高。

> **第三十七、三十八轮 · I1 研究定位**　[顶会对照、支持集命题与反例](docs/research/i1_focus_20261229.md)。DensePASS100 五折折外：R38 正查询召回 +0.580 个百分点，缺席报警 101→100，未新增。全图 mIoU 60.2954%→60.5112%，差值区间含零；收益来自已有语义支持的类别。

> **第三十四至三十六轮 · I1 全图分割**　[原始基线、语义校准与文本增量](docs/research/round34_36.md)。R36 相对同图原始 `d18` 的全图 mIoU 变化为 DensePASS40 −0.007、SynPASS80 +0.102、SynPASS86 +0.202 个百分点。仅末组区间高于零，三组缺席报警增多，未替换默认。

> **第二十九至三十三轮 · I1 盲区定位与复核**　[选区、局部分割、错配对照及复算](docs/research/round29_33.md)。DensePASS40 的零预测格条件命中率从纯语义 29.26% 升至联合 35.11%，相对错配词的区间含零。未确认稳定分割收益，保留原方案。

> **第二十八轮 · I1 独立文本定位**　[网格定位、同预算纠错与双提名](docs/research/round28.md)。DensePASS40 每词提名 3.125% 面积，按类平均覆盖 10.319% 的漏分像素，胜过错位和错配词；局部写回未稳定胜过几何，保留原方案。

> **第二十七轮 · I1 局部纠错**　[等额排序与拒改补测](docs/research/round27.md)。正确词未稳定胜过几何。DensePASS40 允许拒改后净纠正 840 个像素，同预算几何为 1,080 个；两组 SynPASS 全图仍低于不改。保留原方案。

> **第二十六轮 · I1 类别词对照**　[行人与车辆查询及九项复核](docs/research/round26.md) · [I2、I3 论文证据](docs/research/i2_i3_summary.md)。WildPASS 有效标注区内，几何、正确文本及 12 组错配文本均误报相同的 9 项。召回增量来自单条查询，保留原方案。

> **第二十五轮 · 12 窗同预算对照**　[稀疏覆盖与跨缝窗口对齐](docs/research/round25.md)。空间补点在 SynPASS80 全图提高 0.267 个百分点，另外两组区间含零。联合方案未稳定超过 R16 的 `s12`，保留原基线。

**共同基线与早期实验**

> **第十七至二十四轮 · I1 文本协同**　[实验总表与复算](docs/research/round17_24.md) · [遮除差](docs/research/round18_i1_clip.md) · [SynPASS](docs/research/round19_i1_domain.md) · [WildPASS](docs/research/round20_i1_wild.md) · [自适应尺度](docs/research/round24_i1_adaptive.md)
>
> DensePASS 主划分中，CLIP 遮除差相对原双头少报一次，正查询平均召回提高 0.330 个百分点。六种划分仅一次同时少报且召回不降。相对几何门控，SynPASS 与 WildPASS 误报均减少，但 WildPASS 正查询召回下降 1.730 个百分点。保留原双头作为对照，I2、I3 性能表不变。

> **第十六轮 · 室外四组对照**　[精度、接缝、A800 开销及复算](docs/research/round16.md) · [I1 共同误报](docs/research/round16_i1_audit.md) · [局部邻接](docs/research/round16_i1_local.md) · [偏航秩](docs/research/round16_i1_yaw.md)
>
> [原 I3 补看对照与两种模式说明](docs/research/round16_extra.md)　固定 I2，分别补看 0、1、2 窗。DensePASS100 全图 mIoU 为 60.196%、60.448%、60.512%。两组 SynPASS 也有增益，仍低于原始稠密基线。
>
> 在 100 张 DensePASS 和两组共 166 张 SynPASS 上关闭 I1，联合路径相对稠密基线的全图 mIoU 差分别为 −0.146、−0.089、+0.361 个百分点，三个区间均含零。单开 I3 在两组 SynPASS 接缝区域提高 1.842、1.298 个百分点。在另测的 12 张配对图上，联合路径平均加速 3.64 倍、每图 GPU 能耗降低 62.72%。

> **第十五轮 · I2＋I3 性能与 I1 功能分开评估**　[主表、显存推导与单图入口](docs/research/round15.md) · [七类场景与失败案例](docs/research/round15_scope.md) · [I1 风险与误报](docs/research/round15_i1_utility.md) · [I1 联合选择](docs/research/round15_i1_joint.md)
>
> [两模块同图组合与 45°、90° 偏航实测](docs/research/round15_overview.md) · [数据集和场景覆盖](docs/research/round15_coverage.md) · [I1 全景上下文](docs/research/round15_i1_context.md)
>
> SPAN8 Area5 的 373 张图上，稠密、仅 I2、仅 I3、I2＋I3 的 mIoU 分别为 37.65%、42.55%、41.19%、46.23%。给稠密对照也做存储优化后，A800 上局部缓存联合方案平均加速 2.49 倍，每图 GPU 能耗降低 53.24%，峰值已分配显存仅降低 1.49%（515.15 → 507.48 MiB）。上一轮的大部分峰值降幅来自融合时的临时分配。

> **第十四轮 · 纯视觉性能对照**　[同权重主表与复算](docs/research/round14.md) · [I1 理论](docs/research/round14_i1_theory.md) · [I2 理论](docs/research/round14_i2_theory.md) · [I3 理论](docs/research/round14_i3_theory.md)
>
> 关闭 I1 和新增校准，仅开启 I2＋I3。与同权重的室内 OmniSAM 稠密基线相比，SPAN8 Area5 的 373 张图上 mIoU 从 37.65% 升至 46.23%。在 A800 上另测 12 张配对图，平均耗时从 579.17 降至 208.64 ms，峰值已分配显存从 901.09 降至 534.13 MiB。端侧设备尚待实测。

> **研究更新 · 第十三轮**　[结果与复算](docs/research/round13.md) · [室内微调](docs/research/round13_transfer.md) · [七类场景](docs/research/round13_rooms.md) · [同预算消融](docs/research/round13_factor.md) · [第十二轮联合实验](docs/research/round12_joint.md)
>
> SPAN8 的 373 张 Area5 图上，复用已发布的室内模型与 LoRA，仅用 104 张训练区域校准图拟合输出层。12 窗主方案的八类 mIoU 从 46.23% 升至 53.09%，相同校准方法下较旧 18 窗高 **2.37 个百分点**。类别平衡对照达到 54.45%。在 12 张配对图上，含主方案输出校准的 A800 单图耗时从旧版 628.68 ms 降至 202.74 ms。计时含软件实现差异，不含文本生成。下方历史发布结果保留原实验口径。

> **研究更新 · 第十一轮**　[三项研究结论](docs/research/round11.md) · [A800 速度和精度](docs/research/round11_gpu.md) · [离线复算与单图推理](docs/research/round11_reproduce.md)
>
> DensePASS 100 张开发图上，给逐像素语义对照增加局部文本证据，困难边界准确率从 54.00% 升至 61.77%，全图 11 类宏 IoU 从 58.35% 升至 59.18%。负查询仍有同一组 68/231 触发报警。独立测试的 13 类语义分支采用 10 窗、半圈对称历史和真实记忆坐标，权重文件 42.82 MB，A800 单图平均 362.96 ms，较 18 窗 FP32 流式基线快 **2.69 倍**。8 位仅用于存储，推理恢复 BF16，计时不含文本生成。

> **研究更新 · 第十轮**　[三项模型与验证](docs/research/round10.md) · [离线复算](docs/research/round10_reproduce.md) · [第九轮对照](docs/research/round9.md) · [前期实验](docs/research/round6.md) · [相关论文](docs/research/round9_related.md)
>
> 每图固定 18 次前向，对比相同窗内加权的线性扫描，环形交错扫描在两组地点互斥的 SynPASS 数据上，将接缝两侧各 128 列的 mIoU 分别提高 **2.55 和 1.85 个百分点**。主要收益来自跨缝覆盖。整图分别提高 0.33 和 0.75 个百分点，两组整图区间均含零。DensePASS 上的改善尚不确定。以下原发布版主表保持不变。

基于 OmniSAM 的全景分割研究与演示系统，围绕 **I1 文本↔语义双向协同、I2 按需稀疏记忆检索、I3 预算约束的接缝重观测** 三项方法设计，研究室外跨数据集迁移与室内跨场景适配。

**主要成果：** WildPASS 原生8类 mIoU **37.56% → 57.57%（+20.01 个百分点）**；室内 SPAN8 在同一 checkpoint、同一 LoRA 下 **37.64% → 46.56%（+8.92 个百分点）**。本仓库提供推理代码、可重算的实验账本、适配权重、图表与本机网页工作台。

[三个创新点](#innovations) · [实验主表](#results) · [室内适配](#indoor) · [配置与效率](#controls) · [网页演示](#web) · [快速开始](#start) · [成果下载](#artifacts) · [证据与局限](#evidence)

![室内外原始模型与完整模型的mIoU对比](docs/assets/readme/results_overview.png)

*每行采用各自的数据集与标签空间，仅在同一行内比较。室外与室内训练设置不同，不进行跨数据集 mIoU 平均。*

</details>

## 1. 项目概览与整体框架

全景图像的水平环绕、投影变化、滑窗重叠与类别迁移，会同时影响语义分割、文本指定目标分割和跨视窗一致性。PIERS 在 OmniSAM 语义底座上加入文本证据、记忆选择和接缝补充观测，并将研究实现接入交互网页。

| 研究问题 | 本项目的处理方式 | 已完成的证据 |
|---|---|---|
| 固定语义头缺少新类别，文本候选也可能误检 | I1：可靠性校准、双向协同、开放词汇竞争 | 原生标签空间对比与室内完整模型对比 |
| 重叠窗口积累大量冗余历史记忆 | I2：不确定性排序、类别与边界保护 | token审计、DensePASS配置对照、整机开关实验 |
| ERP接缝附近的局部上下文不足 | I3：有限预算跨缝观测与受控融合 | B=0恒等性质、组合配置与历史选窗对照 |
| 结果需要交互查看和导出 | 本机界面 + SSH GPU推理服务 | 真实任务、GT评分、掩码导出与截图归档 |

```mermaid
flowchart LR
    P["ERP 全景图像"] --> W["环绕裁剪与双向滑窗"]
    W --> V["OmniSAM 语义分支<br/>I2 稀疏记忆检索"]
    V --> S["I3 有限预算接缝重观测"]
    S --> F["冻结的语义概率"]
    P --> T["文本 FoV 裁剪"]
    Q["类别名称 / 文本查询"] --> D["Grounding DINO"]
    T --> D
    D --> M["SAM2 掩码<br/>ERP 回映射与跨窗关联"]
    F --> C["I1 可靠性校准与双向门控"]
    M --> C
    C --> O["语义结果 + 文本目标掩码"]
    O --> U["网页可视化 / 评分 / 导出"]
```

**对照原则：** 每个原始/完整对照共享该任务的语义 checkpoint；室内还共享同一 LoRA 和8类解码器。完整模型额外使用 Grounding DINO、SAM2、校准器与接缝窗口，计算量及附加资源单独披露。室内外沿用相同方法框架，室内使用适配后的任务权重。

<a id="innovations"></a>
## 2. 三个创新点

### I1 · 可靠性门控的文本↔语义双向协同

**目标：** 结合语义模型的像素级判断与文本模型的类别覆盖能力，减少单一路径的漏检和误检。

- **文本→语义：** Grounding DINO 根据类别查询生成框，SAM2 生成掩码。经 FoV 可见区约束、ERP 回映射和可靠性判断后，文本证据对不确定语义区域进行受控修正。开放词汇竞争允许请求原始语义头没有专用通道的类别。
- **语义→文本：** 冻结的语义概率对文本候选进行有界引导、重排或过滤；引导后的掩码不再回流为新的独立证据。
- **可靠性校准：** 室外使用源域校准器；室内在训练区域 calib104 上拟合8类校准器。推理时不更新模型参数，GT不进入推理。

正式文本分支为 **Grounding DINO + SAM2**，室内主实验未使用 CLIP 或历史 Stage2 文本对齐 checkpoint。

**结果解读：** WildPASS 的 curb、crosswalk、truck、bus 在原始13类源域头中没有专用通道，完整模型通过文本路径获得这些类别的输出。整体 +20.01 pp 反映完整协同与开放词汇配置的效果，不能全部归因于某一个子步骤。

![WildPASS八类逐类别IoU对比](docs/assets/readme/wildpass_per_class.png)

实现：[文本分支](src/piers_ljj/text/) · [协同与开放词汇](src/piers_ljj/collaboration/) · [完整融合](scripts/piers/full_model_fusion_v3.py) · [室内校准与融合](scripts/piers/indoor_matched_finish.py)

### I2 · 按需稀疏记忆检索

**目标：** 从重叠滑窗的历史记忆中选择更有用的注意力输入，在预算内保留不确定区域、稀有类与边界信息。

当前配置使用不确定性排序、类别保护配额与历史伪标签上下文，稀有类信息来自训练侧统计。仓库另保留其他检索策略与预算分配研究实现。

| 场景 | dense最大注意力输入 | I2最大注意力输入 | 输入规模缩减 |
|---|---:|---:|---:|
| 室外冻结配置 | 32,768 tokens | 1,024 tokens | 32倍 |
| 室内SPAN8 | 8,192 tokens | 512 tokens | 16倍 |

以上是**最大 Memory Attention 输入长度**的审计结果。dense历史特征仍然驻留；几何与每帧最小保留量影响实际比例，不能据此推导同倍数的显存或整机加速。

**结果解读：** DensePASS 的 I2-only 为60.1447% mIoU，原始模型为60.2961%，属于预算与精度的折中。完整系统中单独开关 I2 的差异为−0.0663 pp，95%区间跨零，详见第5节。

实现：[记忆模块](src/piers_ljj/memory/) · [室外引擎](scripts/piers/full_model_semantic.py) · [室内引擎](scripts/piers/indoor_matched_semantic.py)

### I3 · 预算约束的接缝重观测

**目标：** 针对 ERP 左右接缝连接但局部上下文不足的问题，用有限额外观测补充跨缝信息。

- 根据语义风险、覆盖与几何约束选择有限的跨缝窗口。
- 基础双向滑窗为18次语义前向；B=0/1/2 对应18/19/20次前向。
- 新观测受控融合；B=0时严格退化为基础输出。

**结果解读：** 当前 DensePASS 配置在 I2 底座上，B=0 → B=2 为 **60.1447% → 60.5018%**，提高 **0.3571 pp**。历史独立对照中 adaptive 与 uniform 选窗打平，因此尚未证明自适应选窗优于等预算均匀选窗。

实现：[接缝策略](src/piers_ljj/seam/) · [发布版语义引擎](scripts/piers/full_model_semantic.py) · [室内接缝模块](scripts/piers/indoor_seam_i3.py)

<a id="results"></a>
## 3. 室内外主要实验结果

指标来自已归档的整数混淆矩阵。**pp表示百分点；95% CI为完整减原始的配对图像bootstrap区间。** SynPASS的两个口径使用同一批1,690张图像，但标签空间与推理配置不同，分别报告。

| 数据集 / 标签空间 | 图像数 | 原始 mIoU | 完整 mIoU | 提升 / pp | 提升的95% CI / pp |
|---|---:|---:|---:|---:|---:|
| DensePASS · 标准映射13类 | 100 | 60.2961% | **60.8555%** | +0.5594 | [-0.1762, +1.3930] |
| WildPASS · 原生8类 | 500 | 37.5572% | **57.5670%** | +20.0098 | [+16.3866, +23.2586] |
| SynPASS · 原生22类 | 1,690 | 25.0723% | **25.6163%** | +0.5440 | [+0.3760, +0.7305] |
| SynPASS · 映射13类 | 1,690 | 43.5811% | **43.8665%** | +0.2854 | [+0.1598, +0.4208] |
| Stanford 2D-3D-S · SPAN8 | 373 | 37.6424% | **46.5591%** | +8.9167 | [+8.3126, +9.4728] |

**实验口径：** 室外使用冻结源域权重研究跨数据集迁移；室内使用目标场景训练及校准，研究监督适配后的跨场景表现。DensePASS100是开发验证集，提升区间跨零。WildPASS/SynPASS诊断结果参与过v3修复，需作为开发过程中的迁移证据报告。

<details>
<summary>展开查看 mAcc、PixelAcc、FWIoU 与 mDice（%）</summary>

| 评测口径 | 方法 | mAcc | PixelAcc | FWIoU | mDice |
|---|---|---:|---:|---:|---:|
| DensePASS13 | 原始 | 71.59 | 88.86 | 81.05 | 72.76 |
| DensePASS13 | 完整 | 72.79 | 88.82 | 81.10 | 73.43 |
| WildPASS8 | 原始 | 43.56 | 79.91 | 65.31 | 42.31 |
| WildPASS8 | 完整 | 70.28 | 81.60 | 69.07 | 68.86 |
| SynPASS22 | 原始 | 33.82 | 83.03 | 75.38 | 32.37 |
| SynPASS22 | 完整 | 34.89 | 80.87 | 73.61 | 33.93 |
| SynPASS13 | 原始 | 57.22 | 84.98 | 78.63 | 55.91 |
| SynPASS13 | 完整 | 57.80 | 84.77 | 78.30 | 56.46 |
| 室内SPAN8 | 原始 | 42.98 | 83.17 | 71.98 | 45.90 |
| 室内SPAN8 | 完整 | 52.04 | 86.06 | 76.58 | 56.08 |

mAcc是逐类别召回率的宏平均，PixelAcc是全部有效像素正确率，FWIoU按GT频率加权，mDice是类别Dice的宏平均。整体指标由汇总混淆矩阵计算。mIoU提高不意味着其他指标全部提高，例如SynPASS的PixelAcc存在下降。

</details>

来源：[室外完整主表](results/paper20261109/complete_table.json) · [室内完整主表](results/indoor_matched20261112/indoor_results.json) · [绘图数据与来源SHA256](docs/assets/readme/figure_data.json)

<a id="indoor"></a>
## 4. 室内跨场景适配：同一 checkpoint + 同一 LoRA

使用 **Stanford 2D-3D-S 的 SPAN8 全景预处理设置**，共1,413张1024×512图像：fit832、calib104、val104，area5的373张用于heldout。8类依次为ceiling、chair、door、floor、sofa、table、wall、window，255为忽略标签。

| 项目 | 正式设置 |
|---|---|
| 共享适配权重 | Stage1 `indoor_lora_last.pth` |
| 可训练部分 | SAM2图像编码器rank=4 LoRA + 8类SegFormer解码器 |
| Stage1训练 | fit832，交叉熵，ignore_index=255，固定1,200步 |
| 实测训练loss | 2.2287 → 0.3426；LoRA与解码器联合训练 |
| 原始流程 | 相同适配权重，dense memory，18次语义前向 |
| 完整流程 | 相同适配权重，I2+I3，20次语义前向，加I1协同 |
| I1校准 | 训练区域calib104；完整方法额外使用此校准器 |
| 主结果 | mIoU 37.6424% → 46.5591%，+8.9167 pp |
| 核验 | 权重指纹一致；两侧有效GT像素均155,096,619；越界预测为0 |

共享的是语义checkpoint、LoRA与解码器，额外校准参数与监督用途单独记录。当前权重来自固定步数训练，未宣称达到最佳性能；现有实验也不能分离LoRA和解码器各自的训练贡献。

![室内八类IoU对比](results/indoor_matched20261112/figures/indoor_per_class_iou.png)

桌子 **19.25% → 49.26% IoU**、椅子 **13.73% → 37.55% IoU** 是主要收益；墙面和天花板也有改善。门、窗与沙发仍是弱项，尤其沙发仅0.85% IoU。

![固定三张室内图像的原图GT原始与完整预测](results/indoor_matched20261112/figures/indoor_fixed_examples.png)

*固定取heldout清单索引0、124、248，未按预测成绩筛选；从左到右为原图、GT、原始OmniSAM、完整模型。*

<details>
<summary>查看实测训练曲线与完整逐类数值</summary>

![Stage1实测训练loss](results/indoor_matched20261112/figures/indoor_stage1_training_loss.png)

| 类别 | 原始IoU / % | 完整IoU / % | 差异 / pp |
|---|---:|---:|---:|
| ceiling | 83.43 | 88.79 | +5.37 |
| chair | 13.73 | 37.55 | +23.82 |
| door | 5.29 | 9.13 | +3.84 |
| floor | 92.63 | 93.93 | +1.31 |
| sofa | 0.00 | 0.85 | +0.85 |
| table | 19.25 | 49.26 | +30.02 |
| wall | 66.55 | 71.52 | +4.96 |
| window | 20.26 | 21.44 | +1.17 |

</details>

协议与证据：[配置](configs/piers/INDOOR_Matched_Fold1.yaml) · [完整性核验](results/indoor_matched20261112/FINAL_VERIFICATION.json) · [划分与来源](results/indoor_matched20261112/provenance_check.json) · [室内复现](REPRODUCE_INDOOR.md)

<a id="controls"></a>
## 5. 模块配置对照与效率

### 已完成的组合配置

| 配置 | DensePASS100 mIoU / % | 室内373 mIoU / % |
|---|---:|---:|
| 原始OmniSAM | 60.2961 | 37.6424 |
| I2-only，B=0 | 60.1447 | — |
| I2 + I3，B=2 | 60.5018 | 42.0019 |
| 完整I1 + I2 + I3 | 60.8555 | 46.5591 |

室内I2+I3核心比原始提高 **+4.3595 pp**，加入I1后再提高 **+4.5572 pp**。这是已测组合之间的差异，不能分别确定室内I2、I3的独立贡献；“—”表示该主表未测配置。

另有DensePASS完整系统的 **I2单独开关控制**：不启用I2为60.9218%，启用后60.8555%；差异−0.0663 pp，95% CI [−0.5544, +0.3502]。三张固定图像的小样本整机均值为13.457 → 13.382秒，约下降0.56%，没有显存节省证据。

来源：[组合精度](results/paper20261109/memory_component_accuracy.json) · [整机I2开关](results/paper20261109/full_I2_toggle.json) · [历史I3对照](docs/piers/INNOV3_成果文档_接缝按需补看.md)

### 记录的整机开销

下表为RTX6000D上每个口径 **3张固定图像 × 每图2次测量**的串行均值，排除首次权重加载，包含真实文本分支、进程通信与结果写出。

| 室外口径 | 原始·秒/图 | 完整·秒/图 |
|---|---:|---:|
| DensePASS13 | 4.603 | 13.009 |
| WildPASS8 | 4.205 | 16.094 |
| SynPASS22 | 4.358 | 19.472 |
| SynPASS13 | 4.069 | 12.513 |

上述口径记录的整设备峰值占用约为原始6,457 MiB、完整9,522 MiB。完整模型以更多计算获得精度与类别覆盖收益，**尚未实现相对原始模型的整机加速或显存优势**。室内记录的是阶段计算耗时之和，不能与本表直接比较；网页耗时还包含加载与传输。

来源：[DensePASS效率](results/paper20261109/densepass_efficiency.json) · [其他室外效率](results/paper20261109/native_efficiency.json) · [效率工作交接](docs/piers/CURSOR_EFFICIENCY_HANDOFF_20261111.md)

<a id="web"></a>
## 6. 网页系统与真实推理展示

网页采用 **本机FastAPI界面 + SSH通道 + GPU推理服务**。本机不需要GPU版PyTorch，服务器须预先准备模型与权重。

![真实室内完整模型网页推理截图](results/indoor_matched20261112/web/workbench.jpg)

*截图来自真实网页任务，图上精度属于当前单张图像，与373张整体指标分别报告。*

- **场景与查询：** 支持街景/室内；文本留空采用默认类别，也可指定类别或已收录的常见中文别名。
- **结果查看：** 原图、语义、实例、滑动对照、透明度、缩放拖动，以及类别/实例突出显示。
- **评分与导出：** 用户提供GT后计算单图指标，GT仅在本机评分，不发送给模型。导出类别ID、16位实例ID、叠加图、JSON审计与ZIP。
- **任务管理：** 历史记录、阶段进度、GPU互斥、空闲卸载与手动释放。
- **真实验收：** 3张固定室内网页预测与正式实验对应预测逐像素一致；归档了9张结果截图和1张实验对比页截图。

室内SPAN8默认类别及其子集使用适配完整模型；包含其他类别的室内请求使用单独标注的通用文本路线。实例数量为关联后的模型估计，尚未测实例AP。

查看：[网页部署](apps/panorama_web/README.md) · [验收记录](docs/piers/INDOOR_WEB_RELEASE_20261112.md) · [像素一致性记录](results/indoor_matched20261112/web/verification.json)

<a id="start"></a>
## 7. 快速开始

### CPU核验已归档结果

```bash
git clone https://github.com/21Liujj/piers.git
cd piers
python -m pip install numpy pillow
python scripts/paper/reproduce.py verify-ledgers
python scripts/piers/verify_indoor_results.py
```

室外命令重算4个口径；室内核验373张、3种配置的五类汇总指标、逐类IoU、源码及校准器指纹。此过程读取账本，不启动训练或新推理。

### GPU推理环境

记录环境为Linux x86_64、Python 3.12、PyTorch 2.8.0+cu128、transformers 4.57.6、RTX6000D，见[版本清单](requirements-paper-20261109.txt)。其他平台需使用相应PyTorch/CUDA环境。

```bash
python -m pip install -r requirements-paper-20261109.txt
python -m pip install -e . --no-deps
python scripts/paper/reproduce.py fetch-assets
```

按[室外指南](REPRODUCE.md)准备数据、生成清单并运行对照；室内按[室内指南](REPRODUCE_INDOOR.md)下载Stage1权重、安装协议与校准器。室内保留原服务器路径要求，需先布置目录。两个SAM2后端使用独立进程以避免命名空间冲突。

### Windows本机网页

```powershell
python -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r apps/panorama_web/requirements.txt
.\.venv-web\Scripts\python.exe apps/panorama_web/app.py --port 8010
```

打开[http://127.0.0.1:8010](http://127.0.0.1:8010)，在连接设置中配置GPU服务器。密码只保存在进程内存；不要提交密码、令牌与个人连接配置。完整前置条件见[网页README](apps/panorama_web/README.md)。

<a id="artifacts"></a>
## 8. 仓库结构与成果下载

```text
apps/panorama_web/                本机网页、SSH传输与GPU服务
src/piers_ljj/                    几何、文本、协同、记忆与接缝模块
scripts/paper/                   室外复现、核验、README绘图
scripts/piers/                   室内训练、正式推理、校准和评分
experiments/paper20261109/        冻结室外运行时
configs/piers/                   数据协议、实验矩阵与任务配置
results/paper20261109/            室外主表、整数账本与效率证据
results/indoor_matched20261112/   室内主表、划分、校准器、图表与网页核验
assets/                          权重下载索引与小型校准器
docs/                           方法记录、验收说明与README图表
tests/                          协议、几何、融合等测试
```

| 下载入口 | 内容 |
|---|---|
| [室内与网页v0.4](https://github.com/21Liujj/piers/releases/tag/v0.4-indoor-20261112) | 186 MB共享权重、完整逐图记录、网页案例与截图 |
| [室外冻结v0.3](https://github.com/21Liujj/piers/releases/tag/v0.3-paper-20261109) | 室外推理权重与复现资源 |
| [室内附件索引](assets/indoor20261112/release_assets.json) | 文件大小、下载地址与SHA256 |
| [室外权重索引](assets/paper20261109/weights.json) | 所需权重与校验值 |
| [中文实验与论文结果草稿](docs/piers/experiments/INDOOR-MATCHED-DINO-20261112/RESULTS_AND_THESIS_DRAFT.txt) | 室内方法、结果分析、结论范围与复现说明 |

代码和小型证据保存在Git，大权重与完整预测包通过Releases提供。原数据集图像及标签需按原来源获取；网页附件仅含3张固定演示样例。

<a id="evidence"></a>
## 9. 可复现性、结论范围与致谢

**已保存的证据：** 精确输入清单及哈希、逐图整数混淆矩阵、checkpoint/LoRA指纹、校准器、训练日志、原始实验源码及环境记录。[发布核验](results/indoor_matched20261112/publication_validation.json)包含18项网页CPU契约测试、4项室内协议测试及新Git checkout验证。README新图直接读取归档JSON，可在安装绘图依赖后运行 `python scripts/paper/readme_figures.py` 重新生成。

解读与使用时需保留以下范围：

1. **训练设置不同：** 室外冻结迁移与室内监督适配分别研究。共享语义权重发生在各原始/完整对照内部，室内外权重不要求字节相同。
2. **测试独立性有限：** DensePASS用于开发，室外目标诊断参与修复。室内仅一折、一组训练种子，fit/calib真实房间隔离未核验，heldout曾用于smoke诊断；图像bootstrap不能消除同房间视角相关性。
3. **模块证据有边界：** 组合收益不代替独立消融，已注册配置不等于全部完成测量。历史CLIP、六arm及不同预算记录保留各自协议，不与主表混用。
4. **性能仍有弱项：** 门、窗、沙发精度有限，LoRA未证明最优；整机加速、显存节省和Jetson最终部署效果尚未建立。
5. **演示与评测分开：** 单图指标、实例估计与交互耗时不能替代全量语义指标、实例AP或隔离的端到端效率测试。

本项目基于[effective_omnisam](third_party/effective_omnisam/)的OmniSAM实现，使用[Grounded-SAM2相关代码](third_party/grounded_sam2/)、Grounding DINO与SAM2，感谢上述工作及DensePASS、WildPASS、SynPASS、Stanford 2D-3D-S数据集作者。第三方代码、模型与数据的使用范围请查看对应来源和许可证；本仓库不重新授权第三方资产。
