# 全景分割验证覆盖与下一轮场景选择

**先分清两个问题。** 若要验证新视觉模型能否换场景，首选未参与开发的新建筑。若要验证文本协同能否减少误报并保留召回，首选按城市或采集路线隔离、逐类标注明确的真实街景。现有数据中最值得优先排查的是 SynPASS 雨天退步，以及室内桌椅以外的弱类。本页新增对历史混淆计数的分层复算，未追加模型推理。

## 1　当前实际测过的开关

I1 是文本判断和局部写回，I2 是稀疏记忆，I3 在早期发布版指额外跨缝补看，在 R15 室内视觉版指重排既有观测为四组三窗环形历史。以下 mIoU 为各自标签集上先汇总混淆计数再取类别平均的百分数。不同列的模型版本、词表或输出校准可能不同。

| 数据与来源 | 已完成的配对比较 | 结论边界 |
|---|---|---|
| [SPAN8 Area5 373 张，R15](round15.md) | I1 和输出校准关闭。稠密十八窗 37.645，单开 I2 为 42.554，单开 I3 为 41.187，I2＋I3 为 46.231。交互差 +0.135 [−0.301, +0.579] 个百分点。 | 已有视觉四格。联合配置还恢复稀疏键坐标。缺同一新版视觉链路的四个 I1 开启格，无法声称三项超加性协同。 |
| [同批室内，历史适配版](../../results/indoor_matched20261112/indoor_results.json) | 稠密十八窗 37.6424，I2＋旧 I3 二十窗 42.0019，再开旧 I1 为 46.5591。 | 共享室内 LoRA 和解码器。旧文本校准器使用训练区 104 张。不能用 46.5591 减去 R15 的 46.231 估计新版文本作用。 |
| [DensePASS100，旧开关](../../results/paper20261109/memory_component_accuracy.json)及[整机 I2 对照](../../results/paper20261109/full_I2_toggle.json) | 原始 60.2961，单开 I2 为 60.1447，I2＋旧 I3 为 60.5018，三项全开 60.8555。另有 I1＋旧 I3 关闭 I2 为 60.9218。 | 13 类开发集，旧全开与原始差 +0.5594 [−0.1762, +1.3930]。未形成八格完整消融。 |
| [DensePASS100，R12](round12_joint.md)及 [R15 I1](round15_i1_utility.md) | R12 用归档文本候选配三条语义路径，index10 上局部联合相对逐像素语义 60.009 → 60.914，相对简单文本仅 +0.075 个百分点。R15 另测召回单头，原拆分误报由 25 增至 27，召回由 64.120% 增至 64.396%。 | 13 类全图与 11 查询的报警和召回须分开。后者是历史候选重放，未测新版全系统端到端耗时。[加入上下文](round15_i1_context.md)也未同时改善误报和召回。 |
| [WildPASS 与 SynPASS，历史室外版](../../results/paper20261109/complete_table.json) | WildPASS 500 张原生八类 37.5572 → 57.5670。SynPASS 同一批 1,690 张映射十三类 43.5811 → 43.8665，原生二十二类 25.0723 → 25.6163。 | 原始对旧三项全开。WildPASS 有四类在原头中无专门通道，收益包含词表扩展。两组资料均参与过历史调试，见[发布说明](../../README.md#results)。 |
| [WildPASS 去重 400 张，R13](round13_wild.md) | 仅道路、人行道、行人、车辆四组共享类。fp18 为 80.108，ring10 为 79.821，orbit10 为 79.793，index10 为 79.760，index14 为 79.919。 | 原始 13 通道取最大，四类有效像素覆盖 27.232%。未测当前室内十二窗和完整文本联合。 |

**效率也须同口径。** [R15 计时与能耗](../../results/round15/metrics.json)的 A800 室内视觉对照给稠密基线同样做存储优化，平均 534.28 → 214.83 ms，94.39 → 44.14 J/图，峰值已分配 515.15 → 507.48 MiB。时间和能耗重复使用 12 张图，未含文本。历史 [RTX6000D 整机](../../results/paper20261109/densepass_efficiency.json)含文本和进程通信，DensePASS 三张固定图平均 4.603 → 13.009 秒。两批数据不能拼成新版全系统加速比。

## 2　新增复算，历史联合模型在哪些场景失效

### 对 WildPASS 先去重再评原生八类

按[两组图像清单](../../configs/piers/paper20261109/datasets)的标准化 RGB 哈希排除与 DensePASS100 相同的图像，剩余 ID 集合与 [R13 清单](../../results/round13/wild/protocol.json)完全相等。保留[历史八类计数](../../results/paper20261109/wildpass8_histograms.npz)的全部预测列，超出八类的预测仍计入漏检。400 张共 92,547,785 个有效像素，原始 **37.808% → 旧全开 56.551%**，差 **+18.742 [15.158, 22.170]** 个百分点。区间按图配对抽样。相同 400 张在上一表 R13 四类协议下仅有 89,234,637 个有效像素。去重解决了完全相同 RGB 的问题，仍不能排除相邻视角及历史方案选择的影响。

### 对 SynPASS 按地点整组重采样

按[原始路径](../../configs/piers/paper20261109/datasets/synpass_samples.json)提取天气和地点名，分别重算[十三类](../../results/paper20261109/synpass13_histograms.npz)和[二十二类](../../results/paper20261109/synpass22_histograms.npz)。全体有 166 个不同地点名。MAP_6_point21、MAP_6_point31、MAP_6_point41 横跨天气目录，跨天气拆分时仍要将同名地点放在同一侧。表中每个值为旧三项全开减原始的 mIoU 百分点，方括号为逐项 95% 区间。

| 天气 | 图像 / 地点名 | 映射十三类 | 原生二十二类 |
|---|---:|---:|---:|
| 全部 | 1,690 / 166 | +0.285 [0.097, 0.488] | +0.544 [0.245, 0.849] |
| 多云 | 420 / 42 | +0.529 [0.261, 0.838] | +0.870 [0.219, 1.494] |
| 雾 | 430 / 43 | +0.863 [0.455, 1.192] | +1.234 [0.694, 1.771] |
| 雨 | 430 / 43 | **−0.346 [−0.606, −0.073]** | **−0.406 [−0.856, 0.052]** |
| 晴 | 410 / 41 | +0.583 [0.224, 0.957] | +0.701 [0.300, 1.220] |

雨天十三类从 36.019% 降至 35.672%，二十二类从 20.729% 降至 20.323%。不同天气的地点与类别构成也不同，尚不能把差异归因于降雨。两个标签体系共用图像，不能当成两次独立验证。此处分层为事后诊断，区间未作多重校正，重采样单位也不同于旧发布表的单图。

### 室内已有七类场景，主要空缺在新建筑和弱类

[R15 室内分层](round15_scope.md)中，走廊 165 张、办公室 159 张，两者占 324/373。视觉联合相对稠密在这两组分别提高 4.773、9.018 个百分点。大厅只有一个名称组，卫生间只有两组，不能据此判断同类新建筑上的表现。桌椅贡献整图增量的 71.97%，沙发仅占有效标注的 0.214%。[早期 134 张](round13_indoor.md)属于 373 张的子集。68 个名称组不等于经过核实的物理房间数。

## 3　下一轮按什么顺序扩展

| 优先级 | 场景与数据 | 研究目标与执行标准 |
|---|---|---|
| 先做归因 | 同一 Area5 与 DensePASS 的开发复核 | 在各自视觉底座内完成 I1、I2、I3 的八个开关组合。室内先补四个打开文本的格子，保持权重、词表、输入分辨率、输出校准和文本预算一致。室外另行定义适用的窗口布局，避免把室内尺寸直接套到街景。固定词表与新增类别分表，设简单文本、错位文本对照。 |
| 首选室内外测 | [仓库列出的 Matterport3D 验证集方案](round13_related.md#5真实场景的验证层次) | 用冻结室内权重跨建筑验证。先核实访问许可、实际建筑 ID、全景投影、原始标签和忽略值，再冻结共享八类映射。按建筑聚类、逐楼报告，另列桌椅以外六类、门窗与沙发召回。仓库尚无该外测的冻结成绩，未确认本地已有数据。 |
| 首选室外外测 | 未参与训练、校准、调试的新城市或独立采集路线 | 同时覆盖雨天、夜间、遮挡和正常光照。优先选择可核实路线及完整类别标注的全景。先确定类是否真缺席，未标注类不作负例。固定 I1 的强语义对照、误报目标和可接受召回损失，在同一批图上测误报率差和召回差。缺标签图只能验证旋转稳定性、延迟等无真值指标。 |
| 并行诊断 | SynPASS 雨天与同地点成对天气 | 用已见雨天图定位误差来自哪一支，分接缝和内部报告各类混淆。若能获得同地点、同姿态的成对天气新渲染，整地点隔离后再检验天气影响。既有雨天不能重新命名为独立留出集。 |

**统一验收口径。** 在看新标签前冻结数据排除清单、权重指纹、候选生成、位置恢复、布局、校准器、主比较与停止规则。先按建筑、路线或采集批次分组，再核对解码 RGB 哈希、水平移位副本及近邻重复。同组所有帧和增强版本只进入一个划分，评价后不回调阈值。主表并列有效像素覆盖率、汇总 mIoU、逐类支持量、接缝与内部、负查询报警数与正查询召回。原始 RGB 旋转后重新执行文本生成。全系统计时包括检测、掩码、跨窗合并与写回，缓存重放单列。新场景不足以分组时给逐组数值，说明不确定性。

## 4　复算本页新增两项统计

在仓库根目录用 Python 与 NumPy 运行。每次按组抽样，组内帧完整保留，两个模型共享权重，空并集记零。输出依次为组数、图数、有效像素、原始与全开 mIoU、差值及区间。

~~~python
import json
from pathlib import Path
import numpy as np

def records(name):
    p = Path("configs/piers/paper20261109/datasets") / (name+"_samples.json")
    return json.loads(p.read_bytes())["samples"]

def report(z, keep, groups):
    names, ix = np.unique(np.asarray(groups)[keep], return_inverse=True)
    m = len(names)
    rng = np.random.default_rng(1234)
    w = np.vstack([np.ones(m), rng.multinomial(m, np.full(m, 1/m), 10000)])
    vals = []
    for arm in ("original", "full"):
        h = z[arm][keep]
        t = h.diagonal(axis1=1, axis2=2)
        u = h.sum(2)+h.sum(1)[:, :t.shape[1]]-t
        if arm == "original":
            truth = h.sum(2)
        assert np.array_equal(truth, h.sum(2))
        stats = np.zeros((m, 2, t.shape[1]))
        np.add.at(stats, ix, np.stack([t, u], 1))
        p = (w @ stats.reshape(m, -1)).reshape(len(w), 2, -1)
        vals.append((100*p[:, 0]/p[:, 1].clip(1)).mean(1))
    d = vals[1]-vals[0]
    print(m, keep.sum(), truth.sum(), vals[0][0], vals[1][0], d[0],
          np.quantile(d[1:], [.025, .975]))

root = Path("results/paper20261109")
dense = {r["canonical_pixel_sha256"] for r in records("densepass")}
wild = {r["image_id"] for r in records("wildpass") if r["canonical_pixel_sha256"] not in dense}
protocol = json.loads(Path("results/round13/wild/protocol.json").read_bytes())
assert len(wild) == 400 and wild == {r["key"] for r in protocol["rows"]}
with np.load(root/"wildpass8_histograms.npz", allow_pickle=False) as z:
    report(z, np.isin(z["image_ids"], list(wild)), z["image_ids"])
syn = {r["image_id"]: r["source"]["path"].split("/") for r in records("synpass")}
for n in (13, 22):
    with np.load(root/f"synpass{n}_histograms.npz", allow_pickle=False) as z:
        weather = np.array([syn[k][2] for k in z["image_ids"]])
        group = np.array([syn[k][4] for k in z["image_ids"]])
        for key in ("all", "cloud", "fog", "rain", "sun"):
            print(n, key)
            report(z, np.ones(len(group), bool) if key == "all" else weather == key, group)
~~~
