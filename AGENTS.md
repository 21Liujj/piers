# PIERS 工作入口

在仓库根目录工作。先读[当前交接](docs/research/HANDOFF.md)，再选一项。下钻时只打开用到的函数或表格，跳过历史 README、整批指标、缓存和第三方源码，除非任务需要。

| 任务 | 必读技能 |
|---|---|
| 文本与语义协同、误报、召回 | [I1](.agents/skills/piers-i1/SKILL.md) |
| 稀疏记忆、位置编码 | [I2](.agents/skills/piers-i2/SKILL.md) |
| 全景扫描、补看 | [I3](.agents/skills/piers-i3/SKILL.md) |
| 数据集、配对复算 | [评测](.agents/skills/piers-eval/SKILL.md) |
| 北京主机、缓存、迁移 | [运行环境](.agents/skills/piers-runtime/SKILL.md) |
| 论文、理论、证据 | [论文](.agents/skills/piers-paper/SKILL.md) |
| 前后端和推理接口 | [网页](.agents/skills/piers-web/SKILL.md) |

研究脚本在 `scripts/paper/`，库在 `src/piers_ljj/`。优先复用权重和计数，只做必要的微调。I1 功能与关闭 I1 的 I2、I3 性能表分开。先冻结输入、对照和指标，再评分。保留负结果。

先查工作区改动。新增结果按轮存档，复算后更新交接和对应技能。只提交任务文件，不上传登录信息、原图、模型或临时输出。
