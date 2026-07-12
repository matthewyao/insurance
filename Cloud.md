# Cloud.md

## 项目概要

本项目是“保险监管处罚案例知识库与合规审查智能匹配”演示与竞赛工程，核心目标是把监管处罚案例、风险类型、原始处罚文本和查询话术组织成可验证、可解释的检索与重排链路。

当前线上演示入口：

```text
Cloudflare：https://yale-headphones-hygiene-celebrity.trycloudflare.com/
公网 IP：http://106.15.0.166/
```

远端部署目录：

```text
服务器：root@106.15.0.166
/workspace/insurance-compliance-rag
```

本地开发目录：

```text
/Users/yk/Desktop/insurance-compliance-rag
```

## 核心能力

- 竞赛检索：支持 query 到 TopK 处罚案例的召回、重排、风险类型输出和证据解释。
- 评测复现：支持 train180、valid120、train、validation 等数据集评测，页面默认展示 v46 稳定方案指标。
- 案例库查询：支持按风险标签、关键词、案例编号查询处罚案例。
- 提交文件：支持生成和下载 `retrieval_submission.jsonl`。
- 开源栈映射：保留 RAGFlow、Dify、KAG/OpenSPG、Microsoft GraphRAG 的本地源码和替换路径说明。

## 主要目录

```text
app/server.py                 FastAPI 入口、API 路由、访问密钥校验
app/config.py                 路径、端口、TOP_K、访问密钥等运行配置
app/competition.py            竞赛数据导入、召回、重排、评测、提交文件生成
app/retrieval.py              本地案例检索能力
app/workflow.py               合规审查流程编排
static/index.html             当前公网演示首页和工作台
static/index_legacy.html      旧版工作台，对比用
MIGRATION.md                  换服务器迁移方案、恢复步骤和验收清单
docs/                         架构和数据格式文档
过程文档/                     版本实验、部署记录、复盘沉淀
outputs/baselines/            历史评测基线快照
open-source-stack/            本地开源组件启动脚本和运行环境，已被 gitignore 忽略
```

## 本地启动

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
python3 -m pip install -r requirements.txt
python3 scripts/run_server.py
```

默认监听：

```text
http://127.0.0.1:8010
```

`scripts/run_server.py` 会读取：

```text
open-source-stack/runtime.env
```

其中可配置 `APP_HOST`、`APP_PORT`、`DATABASE_PATH`、`TOP_K`、`APP_ACCESS_KEY` 等变量。

## 公网访问与访问密钥

公网访问同时支持 Nginx 直连和 Cloudflare tunnel：

```text
http://106.15.0.166/ -> Nginx :80 -> http://127.0.0.1:8010
https://yale-headphones-hygiene-celebrity.trycloudflare.com/ -> http://127.0.0.1:8010
```

应用、Nginx 和 Cloudflare tunnel 均由 `systemd` 管理并开机自启，对应服务名：

```text
insurance-compliance-rag.service
nginx.service
insurance-compliance-tunnel.service
```

访问控制规则：

- `/` 首页保持可打开，用于显示访问密钥输入界面。
- `/api/access/status`、`/api/access/verify`、`/api/access/logout` 用于密钥状态、验证和退出。
- 其他 `/api/*` 接口必须通过访问密钥或已验证 cookie。
- 直接打开 `/static/*.html` 也需要已验证访问，避免绕过首页进入旧版工作台。
- 前端只保存当前标签页会话内的密钥，并通过 `X-Access-Key` 请求头调用后端。
- 后端以 `APP_ACCESS_KEY` 为准，不把密钥硬编码到前端或代码里。

当前部署密钥位置：

```text
open-source-stack/runtime.env 的 APP_ACCESS_KEY
```

不要把真实密钥写入 issue 评论、Git 元数据、README 或可公开提交的文档。需要轮换时，修改远端和本地运行环境里的 `APP_ACCESS_KEY` 后重启服务。

## 开发规范与约束

- 优先保护现有竞赛指标和版本记录，不做无关重构。
- 修改召回、重排、评测逻辑时，必须保留对应过程文档或 baseline，说明采用/未采用原因。
- 不把测试集答案、密钥、API token、私有服务密码写入可提交文件。
- `open-source-stack/`、`data/`、`work/`、`logs/`、大体积 raw corpus 已在 `.gitignore` 中忽略。
- 前端页面以真实可用工作台为主，不做纯展示型落地页。
- 涉及公网部署时，改完本地文件后需要同步到远端 `/workspace/insurance-compliance-rag` 并重启服务。
- API 权限类改动必须同时验证未授权 401、正确密钥通过、页面可正常初始化。
- 换服务器迁移时先读 `MIGRATION.md`，不要只依赖 Git，因为运行密钥和本地数据不在 Git 里。

## 近期关键变更

- 首页视觉升级为参赛汇报版，保留评委可直接操作的验证工作台。
- 修复首页右侧链路示意区域的指标格栅重叠问题：`rank-strip` 从绝对定位改为正常布局流，并优化窄屏缩进。
- 增加访问密钥流程：公网入口先输入密钥，未授权时不能调用真实后台 API，也不能直接打开旧版 HTML 工作台。
- 新增本文件作为后续开发上下文入口。

## 验证清单

访问控制改动后至少检查：

```bash
curl -i https://yale-headphones-hygiene-celebrity.trycloudflare.com/api/health
```

未带密钥时应返回 401。

```bash
curl -i https://yale-headphones-hygiene-celebrity.trycloudflare.com/
```

首页应返回密钥输入界面。

输入正确密钥后检查：

- 首页指标能刷新。
- 案例库能加载。
- 召回验证能返回结果。
- `/api/health` 带 `X-Access-Key` 后返回正常。
- 旧版工作台在未登录时不能直接打开，登录后可打开。
