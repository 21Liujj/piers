# I1　如何证明跳过的查询确实没有读取额外描述符

[R34](round34_i1_defer.md)说明分数接近判决阈值时才需要追加证据。本轮把模型导出、按需调用、参考判决核对三步分开。用同一批特征复核功能，未运行视觉编码器。

## 1　导出与单图验证

1. 重新拟合 6 种划分各 5 个测试折。把标准化量折入参数，导出[评测参数包](../../results/round35/i1_lazy/evaluation.npz)。包内含学生、完整教师、[合并双头](round33_i1_merge.md)、各自的阈值和半径、划分与列名。每张开发图只能用未参与拟合该图的对应折。它不是针对新图训练的单一发布权重。
2. [单图函数](../../scripts/paper/round35_i1_gate.py)先仅用 11 个类别的预测面积和 32 列基础特征产生请求。测试夹具按这些索引从离线表取出九列可选描述符，构造仅含请求项的临时字典。未请求的行在字典中不存在。函数通过回调读取后逐项移除，每次准确核对索引、读数与空字典。无请求时从不调用回调。
3. 运行时不接收真值和参考门控。离线测试程序在完成单图决定后，与 R34 的门控、请求位图及 R33 的教师输出比较。另测面积 15、16 的边界、分数恰好相等、全部请求和完全跳过。完整特征仍在离线评测进程中用于导出和核验；这些检查约束的是门控函数对额外列的访问。

## 2　不同教师需要各自校准

| 方案 | 主划分请求 / 955 | 六划分请求合计 / 5,730 | 对各自教师的差异 / 6,600 | 对 R26 完整教师的差异 |
|---|---:|---:|---:|---:|
| 32 维学生，追加 15 个双头 | 60 | 362 | 0 | 0 |
| 32 维学生，追加合并双头 | 61 | 363 | 0 | 1 |

合并教师在偏移 (3,4) 的一项上已经与完整教师不同。两套分流各自复现了自己的教师。不能把合并版写成完全等价替换。两者主划分都保留 R26 的 24 次误报和 64.520% 正查询平均召回。

每折学生原始系数占 528 字节，完整教师 10,080 字节，合并教师 672 字节，使用双精度，均含截距。数值只计线性系数，不含模型骨干、描述符生成、阈值和归档元数据。一次回调可能需要多次视觉前向，同图多个查询也可能共享图像编码。此处不能推出对应的实际加速比。

## 3　复核与调用

先运行[完整复核](../../scripts/paper/round35_i1_lazy.py)，再看[指标表](../../results/round35/i1_lazy/metrics.json)的 lookup_count、vs_own_teacher 和 vs_R26 字段。

~~~bash
python -B scripts/paper/round35_i1_lazy.py verify
~~~

在 scripts/paper 可导入时，调用者传入一张图的 area、cheap 和 fetch。cheap 的列顺序对应参数包 columns 的前 32 项，回调返回所请求类别按顺序排列的其余九列。以下为指定评测折的接口示意。

~~~python
import numpy as np
from round35_i1_gate import predict_one

def evaluate_panorama(image_index, split, area, cheap, fetch):
    with np.load("results/round35/i1_lazy/evaluation.npz", allow_pickle=False) as p:
        fold = int(p["fold"][image_index])
        key = split, fold
        return predict_one(area, cheap, p["student"][key], p["full"][key],
                           p["threshold"][key][0], p["radius"][key][0], fetch)
~~~

完整教师使用下标 0 的阈值与半径。换用 merged 时两项均改为下标 1。角度、尺寸、类别顺序和精度须与原始导出一致。
