# 第十一轮复算、推理和计时

## 公开版从统计量开始复算

从仓库根目录运行。使用 Python 3.11、NumPy 2.x、Pillow，保留第七至十轮的历史对照。按需将 all 换成 i1、i2、i3 或 gpu。汇总脚本会逐个启动独立进程，失败时返回非零状态。图表可由同一批配对统计重新生成。

~~~bash
python -B scripts/paper/round11_verify.py --group all --jobs 2
python -B scripts/paper/round11_chart.py
~~~

- [I1](round11_i1.md) 重算折外质量、召回、动作选择与源域迁移。[局部交换](round11_i1_local.md)另核对固定报警、纠错与破坏数。
- [I2](round11_link.md) 重算注意力行的值向量响应、分割误差、逐类分解与线性扫描的硬件测量。
- [I3](round11_active.md) 重算观测位置、共享预算、可行下界与割线上界。[半圈交换](round11_orbit.md)和[经度配准](round11_canon.md)使用归档的混淆矩阵、变化像素数和列签名。
- [轻量化](round11_gpu.md) 重算三个队列的精度与配对区间、同图计时、读取张量和显存峰值。

公开统计不包含第三方模型、原始全景图、逐像素标签或完整的每图概率。离线复算可以核对聚合计算及记录之间的关系。重新从原始图像验证分割结果和运行时间需要另行执行下列推理。

## 重跑 GPU 实验

在独立的研究副本中沿用[第九轮环境](round9_reproduce.md)和[第十轮逐图输出](round10_reproduce.md)。需要可用的 CUDA GPU、BF16 支持、原始权重、数据、标签和历史预测缓存。主要命令假定在仓库根目录执行。脚本使用排他文件创建，复算时请保留旧记录，在新副本中选择未写入本轮输出的目录。推理进程只读输入，评分进程在预测冻结之后读取真值。多个精度实验可以并行，但计时务必独占同一 GPU。

~~~bash
export PYTHONPATH="$PWD/src:$PWD/scripts/paper:$PWD/scripts/piers:$PWD/experiments/paper20261109/runtime"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PIERS_WEIGHTS_ROOT=/path/to/weights

python scripts/paper/round11_lite.py smoke --mode bf
python scripts/paper/round11_lite.py infer --mode bf --workers 6
python scripts/paper/round11_lite_score.py score --workers 4
python scripts/paper/round11_fold.py --device cuda
python scripts/paper/round11_fold_eval.py infer --workers 7
python scripts/paper/round11_fold_score.py score --workers 4
python scripts/paper/round11_merge.py export
python scripts/paper/round11_merge.py infer --workers 4
python scripts/paper/round11_merge_score.py score --workers 4
~~~

记下本次生成的权重摘要。不同 PyTorch 或序列化版本输出的文件摘要可能有差异。将示例中的三个 SHA 变量设置为本次可信导出记录给出的实际值，勿跳过校验。

~~~bash
DIR=runs/round11/lite_probe_bf
BF_SHA=$(python -c 'import json; print(json.load(open("runs/round11/lite_probe_bf/probe.json"))["reduced"]["sha"])')
python scripts/paper/round11_deploy.py --weights "$DIR/semantic_bf.pt" --sha256 "$BF_SHA" \
    --export-compact "$DIR/compact.pt" | tee "$DIR/compact.log"
COMPACT_SHA=$(tail -1 "$DIR/compact.log" | python -c 'import json,sys; print(json.load(sys.stdin)["compact"]["sha256"])')
python scripts/paper/round11_q8.py export --weights "$DIR/compact.pt" --sha256 "$COMPACT_SHA" \
    --output "$DIR/q8.pt" | tee "$DIR/q8.log"
Q8_SHA=$(tail -1 "$DIR/q8.log" | python -c 'import json,sys; print(json.load(sys.stdin)["sha256"])')
python scripts/paper/round11_q8.py infer --weights "$DIR/q8.pt" --sha256 "$Q8_SHA" --workers 4
python scripts/paper/round11_q8_score.py score --workers 4
python scripts/paper/round11_cyclic.py infer --weights "$DIR/q8.pt" --sha256 "$Q8_SHA" --workers 7
python scripts/paper/round11_cyclic_score.py score --workers 4
~~~

独占计时在全部推理、计分结束后运行。每个块重新启动进程，先预热，再测已确定的同一组图像。若机器被占用，先排除并发任务。速度试验可用 resume 继续未完成且协议一致的块，受干扰的测量不能混入最终比较。

~~~bash
python scripts/paper/round11_speed.py run
python scripts/paper/round11_cost.py run
~~~

评分生成的 protocol.json、frozen.json、metrics.json 和每组 *_paired.npz 保留原始字节并转存到对应的 results/round11 子目录。合并版另存 export.json，计时另存各 block 的 JSON。其他方向的独立重跑命令见各专题文档。

## 仅运行一幅全景图

对具备使用权限的已导出 8 位文件，模型构建使用仓库中的 SAM2 结构与配置。加载无需访问原始 SAM2、OmniSAM 权重和历史研究图像。保留 Python 依赖和上述 PYTHONPATH。输入为 2048 × 400 的图，输出为同尺寸单通道类别 PNG，数值范围 0 到 12。请指定新的输出文件名。

~~~bash
python scripts/paper/round11_cyclic.py predict --weights "$DIR/q8.pt" --sha256 "$Q8_SHA" \
    --image pano.png --output classes.png --arm index10
~~~

可选的 index14 增加 4 个观测。ring10 为同周期缩放下的双向交错控制，orbit10 保持半圈对称但不恢复真实位置。两项对照也读取同一份 8 位文件。扩展重参数化版本使用另一个文件和独立入口。

~~~bash
python scripts/paper/round11_merge.py predict --weights runs/round11/merge/weights.pt \
    --sha256 MERGED_SHA256 --image pano.png --output merged.png
~~~

紧凑包只支持所列语义分割路径。运行这两个命令不会启动图像文本提示模型或网页服务。
