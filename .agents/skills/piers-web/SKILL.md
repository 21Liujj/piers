---
name: piers-web
description: 修改或排查 PIERS 全景网页、FastAPI 接口、SSH 传输、远端推理和本地真值评测时使用。
---

# 联调全景应用

按[应用说明](../../../apps/panorama_web/README.md)先建 `.venv-web` 并安装依赖，再在仓库根目录运行契约测试，按需启动本机服务。若使用[一键启动脚本](../../../apps/panorama_web/start.ps1)，测试时改用该脚本在本机用户目录创建的独立环境。

```powershell
.\.venv-web\Scripts\python.exe -m unittest discover -s apps/panorama_web/tests -v
.\.venv-web\Scripts\python.exe apps/panorama_web/app.py --port 8010
```

1. 对照[接口定义](../../../apps/panorama_web/app.py)检查前端。先查询 `/api/health`、`/api/capabilities` 和 `/api/connection`，区分网页可达、功能支持与远端连接。提交图片到 `/api/images` 后再提交 `/api/jobs`，收到 202 后轮询 `/api/jobs/{jid}`，验证完成、失败与取消分支。
2. 沿[传输层](../../../apps/panorama_web/transport.py)、[远端代理](../../../apps/panorama_web/remote_agent.py)、[模型进程](../../../apps/panorama_web/model_worker.py)定位问题。核对远端实际代码目录与权重，本机变量不会自动传到远端。连接凭据不得写入日志或测试样例。
3. 街景走冻结发布版，室内八类及子集走适配版，超出类别表走通用文本路线。分别检查默认词表、输入几何和输出回映原图。真值仅送本地任务的评测接口，核对尺寸与类别编号。无真值时不展示单图精度，历史成绩与本次上传分开展示。
