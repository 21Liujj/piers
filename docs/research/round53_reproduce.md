# R53 · 公开复算与实验重放

[研究报告](round53_indoor.md) · [存档](../../results/round53/) · [原始实验脚本](../../scripts/paper/round53/) · [公开复算程序](../../scripts/paper/round53_verify.py)

## 一、在普通电脑复算

在仓库根目录运行。仅依赖 Python 和 NumPy，无需下载 SPAN8、训练权重或使用 GPU。保留 Python 断言。

```bash
python -B scripts/paper/round53_verify.py verify
```

此命令验证[公开文件 SHA256](../../results/round53/SHA256SUMS)、[协议锁](../../results/round53/lock.json)、训练与推理源码、清单、校准器和预测摘要之间的对应关系。随后以逐图计数重算全部指标、配对变化及判决，核对 800 步记录及利用率。预期最后依次看到 `200 resume_400`、`400 retain_C0` 和 `PASS R53 public replay`。验证程序中的配对重采样自测只使用合成数据。

- [C0](../../results/round53/C0/val_counts.npz)、[A200](../../results/round53/A200/val_counts.npz)、[B200](../../results/round53/B200/val_counts.npz)、[A400](../../results/round53/A400/val_counts.npz)、[B400](../../results/round53/B400/val_counts.npz) 各含 `hist[104,4,8,8]`、`ids`、`groups`、`gt_sha`、`modes`。按图像、输出规则、真值类、预测类排列。最后一条规则 `balanced_calib103` 仅用于近邻敏感性检查。载入使用 `allow_pickle=False`。
- 每一目录的 `model.json` 记录输出校准参数、权重指纹及校准采样摘要，`val.json` 记录逐图预测摘要，`val_scores.json` 记录汇总混淆矩阵和指标。没有发布 RGB、真值图、预测掩码、特征、训练权重或运行缓存。可从计数核算结果。重新逐像素计数需要受控保存的原始预测及合法取得的标注。
- [总表](../../results/round53/tables/val.csv)和[逐图表](../../results/round53/tables/val_images.csv)中比率取 0–1，[差值表](../../results/round53/tables/val_deltas.csv)的 `_pp` 为百分点。逐图 `miou_empty_zero` 只作查看，论文指标使用汇总混淆矩阵。缺席报警列中空白表示该图该类不适用。[案例表](../../results/round53/tables/val_cases.csv)每个比较最多各取三张改善与退化图。
- [训练表](../../results/round53/tables/training.csv)从四个独立训练进程的更新记录提取，仅保留学习率、梯度范数、损失和资源统计。A、B 损失定义不同，两列数值不宜直接比较。[利用率表](../../results/round53/tables/gpu_samples.csv)按阶段保留采样序号、利用率、显存和功耗。训练利用率按全部训练采样加权。并发验证墙钟只计一次。
- 原实验目录 `runs/r53/indoor_20261231_095132/` 的 768 项校验在实验机通过。公开清单另行生成，CSV 行尾统一为 LF。冻结协议保留原始字节，其中有对私有环境、预试记录及未公开文件的哈希引用。公开复算不依赖这些文件。

## 二、在相同布局的实验机重放

下列记录供日后重放。已完成的 R53 无需重跑。使用 Linux 独立研究副本和新运行号，避免覆盖历史文件。专用脚本保留实验时的相对目录层级和工作路径，直接在 `scripts/paper/round53/` 启动会使根目录解析错误。

1. 依照[室内环境说明](../../REPRODUCE_INDOOR.md)和[软件版本](../../results/round53/versions.json)准备依赖。实验采用 A800、Python 3.12.3、PyTorch 2.8.0+cu128。SAM2 使用项目内 effective_omnisam 的实现，确认 `third_party/effective_omnisam/sam/sam2` 指向同目录的 `sam` 包。原脚本要求解释器、工作目录和权重布局与代码一致。
2. 依照[模型指纹](../../results/round53/tables/checkpoints.csv)核对原室内 C0 权重，位于工作区上级的 `piers-main/runs/INDOOR-FOLD1-20261109/train/indoor_lora_last.pth`。SAM2 小模型备用文件位于上级的 `weights/sam2.1_hiera_small.pt`。禁止从室外 13 类初始化。
3. 按[输入清单](../../results/round53/data.json)在上级目录 `data_extra/R53_SPAN8` 准备已获授权的 `images/` 和 `labels_trainid/`。固定版本为 `JunweiZheng/s2d3d@85d4a2203aa3b2bf4c61817e32f39cea1ab24fbb`。冻结划分来自 [SPAN8 训练档案](../../results/indoor_matched20261112/training/)。以下命令使用 `--check`，不请求外部图像。如果原始版本、标签映射或归档不一致，应先定位原因。
4. 在确认没有冲突进程后，执行下方预检。仅在全新副本使用。预试会分配显存，`train_r53.py` 省略 `--until` 时不更新参数。

```bash
set -euo pipefail
cd /root/autodl-tmp/piers-research
P=/root/autodl-tmp/piers-v6/bin/python
S=runs/r53_setup
RUN="indoor_$(date +%Y%m%d_%H%M%S)"
D="runs/r53/$RUN"
test ! -e "$D"
mkdir -p runs
mkdir "$S"
cp scripts/paper/round53/*.py results/round53/data.json "$S/"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B "$S/prepare_span8.py" --check
"$P" -B "$S/preflight.py" --gpu-smoke
"$P" -B "$S/check_c0.py"
for arm in A B; do
    "$P" -B -u "$S/train_r53.py" --arm "$arm" > "$S/dry$arm.log"
done
(cd "$S" && sha256sum *.py data.json > setup.sha256)
"$P" -B "$S/r53_stats.py"
"$P" -B -u "$S/r53_audit.py" "$D"
"$P" -B -u "$S/r53_predict.py" test
"$P" -B -u "$S/r53_jobs.py" "$RUN" baseline
"$P" -B -u "$S/r53_jobs.py" "$RUN" pilot
PYTHONPATH="$S" "$P" -B -c "from r53_jobs import ROOT,job; run=ROOT/'$D'; job(run,'scoreC0','r53_score.py',run,'C0')"
PYTHONPATH="$S" "$P" -B -c "from r53_jobs import ROOT,gpu_batch; run=ROOT/'$D'; gpu_batch(run,'parallel_c0',[('check'+arm,'check_c0.py') for arm in 'AB'])"
"$P" -B -u "$S/r53_flow.py" "$RUN" prepare
```

新副本的 `setup.sha256` 对新副本的源文件和输入清单生成。原实验另外锁定了当时的准备说明和预检文件，二者清单范围有差异。新的运行号、程序路径、日志和计时会产生新的摘要。内含的 [R13 采样和校准核查](../../scripts/paper/round53/r53_predict.py)必须通过。原调度器要求并发预试结论与原串行方案相容。若不满足，停止核查环境与调度，不得跳过断言。

### 正式运行和复核顺序

以下命令沿用上方会话变量。仅在需要重新实验且预检通过时执行。启动后查看总控状态，避免断线后重复启动。

```bash
"$P" -B -u "$S/r53_flow.py" "$RUN" start
"$P" -B -u "$S/r53_flow.py" "$RUN" follow
CUDA_VISIBLE_DEVICES='' "$P" -B -u "$S/r53_verify.py" "$D" all
"$P" -B "$S/r53_tables.py" "$D"
```

`start` 在独立会话启动总控，`follow` 订阅进度。A、B 各自先运行 200 步，第 200 步判决为 `resume_400` 才从各自断点恢复。最终只有 `heldout` 才允许锁定模型、盲预测并一次性复核 Area5。制表脚本创建新目录，只执行一次。`r53_archive.py` 保留了本次收尾时的专用归档逻辑，依赖原始目录、报告和结束标志，公开复算无需调用。

### 已处理的异常

早期 SAM2 配置搜索失败，修正导入顺序后通过。工作进程固定 OpenMP 等线程数，日志监控改用 Linux inotify。并发预试合计吞吐增加约 24.5%，但独占与并发梯度范数未全部严格相等，不能将差异归因于并发。两组训练串行，两个模型验证推理并行。保留[试验判定](../../results/round53/pilot.json)和原运行记录。
