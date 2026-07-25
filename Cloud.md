# Cloud.md

> 本文件是本项目的开发上下文入口，汇总项目定位、目录结构、部署方式、访问入口和关键变更。修改项目结构或部署方式后应同步更新本文。最近更新：2026-07-25。

## 项目概要

本项目是“保险监管处罚案例知识库与合规审查智能匹配”演示与竞赛工程，核心目标是把监管处罚案例、风险类型、原始处罚文本和查询话术组织成可验证、可解释的检索与重排链路。项目包含两条主线：一是竞赛检索/重排链路（面向评测指标），二是运营控制台（面向业务演示，含风险预警大图、数据总览、营销案例检查等，已接入真实聚合数据）。

当前线上演示入口：

```text
Cloudflare：https://sage-duty-toxic-inspector.trycloudflare.com/   （临时域名，重启会变）
公网 IP：  http://106.15.0.166/                                  （稳定入口）
运营控制台：上述任一入口后加 /app（首页验证访问密钥后进入）
```

> Cloudflare Quick Tunnel 域名会在 tunnel 进程重启后变化，以 `journalctl -u insurance-compliance-tunnel` 最新输出为准；公网 IP 入口不受影响，更稳定。

远端部署目录：

```text
服务器：root@106.15.0.166（SSH 22 端口，私钥 /Users/yk/MEM/aliyun.pem）
系统：  Alibaba Cloud Linux
目录：  /workspace/insurance-compliance-rag
```

本地开发目录：

```text
/Users/yk/Desktop/insurance-compliance-rag
```

Git 远程仓库：

```text
git@github.com:matthewyao/insurance.git（分支 main）
注意：SSH publickey 当前被拒，推送走 HTTPS + osxkeychain：
  git -c credential.helper=osxkeychain push https://github.com/matthewyao/insurance.git main
服务器端不是 git 仓库、也无法访问 GitHub，代码更新走 git archive + scp + 解包（见“远端部署”一节）。
```

## 核心能力

- 竞赛检索：支持 query 到 TopK 处罚案例的召回、重排、风险类型输出和证据解释。
- 评测复现：支持 train180、valid120、train、validation 等数据集评测，页面默认展示 v46 稳定方案指标。
- 案例库查询：支持按风险标签、关键词、案例编号查询处罚案例。
- 提交文件：支持生成和下载 `retrieval_submission.jsonl`。
- 运营控制台（`/app`）：登录后默认进入项目指标首页，集中展示 Recall、MRR、风险准确率、数据资产规模与双路召回/融合精排架构；风险预警大图、营销案例检查、案例库和风险标签管理继续保留。
- 开源栈映射：保留 RAGFlow、Dify、KAG/OpenSPG、Microsoft GraphRAG 的本地源码和替换路径说明。

## 页面路由

```text
/         index.html    公网演示首页（访问密钥入口）
/app      app.html      运营控制台（默认落地页为项目指标，含风险预警大图/营销案例检查/案例库/风险标签管理）
/login    portal.html   登录/门户页
/admin    admin.html    后台管理页
```

## 主要目录

```text
app/server.py                 FastAPI 入口、API 路由、访问密钥校验
app/config.py                 路径、端口、TOP_K、访问密钥等运行配置
app/competition.py            竞赛数据导入、召回、重排、评测、提交文件生成
app/retrieval.py              本地案例检索 + dashboard_stats() 运营控制台真实聚合
app/workflow.py               合规审查流程编排
static/index.html             公网演示首页（访问密钥入口）
static/app.html               运营控制台（/app，真实数据）
static/portal.html            登录/门户页（/login）
static/admin.html             后台管理页（/admin）
static/index_legacy.html      旧版工作台，对比用
data/compliance.db            SQLite 数据库（500 案例 / 2098 graph_edges / 577 chunks），被 gitignore
MIGRATION.md                  换服务器迁移方案、恢复步骤和验收清单
docs/                         架构和数据格式文档
过程文档/部署与公网访问记录.md  部署过程与公网访问记录（第 9 节为最新）
过程文档/                     版本实验、部署记录、复盘沉淀
outputs/baselines/            历史评测基线快照
open-source-stack/            本地开源组件启动脚本和运行环境，含 runtime.env，已被 gitignore 忽略
```

## 关键接口

```text
GET /api/health                    健康检查（需访问密钥）
GET /api/stats                     基础统计（cases/chunks/graph_edges/top_risk_tags/top_regulators）
GET /api/stats/dashboard           运营控制台真实聚合（省份分布/风险标签/机构/处罚金额/最新案例）
GET /api/competition/overview      竞赛总览
GET /api/competition/cases         案例库
POST /api/competition/search       检索/重排（返回 risk_types/matches/suggestion/route_trace）
```

运营控制台真实数据来源：`data/compliance.db` 的 `cases` 表（500 行）与 `graph_edges` 表（risk_tag 分布）。省份分布由 regulator/organization 文本关键词匹配聚合；处罚金额由 penalty_action 正则解析 `万元`。月度趋势因 `decision_date` 字段为空，标注为“示意数据”。当前聚合结果：500 案例、24 个省份、12 类风险标签、138 家机构、累计处罚约 5057.83 万元。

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

## 远端部署（更新代码流程）

服务器 `/workspace/insurance-compliance-rag` 不是 git 仓库，且服务器无法访问 GitHub。更新代码走“本地 git archive 打包 + scp + 服务器解包覆盖”：

```bash
# 本地：先提交并推送到 GitHub（HTTPS）
cd /Users/yk/Desktop/insurance-compliance-rag
git add -A && git commit -m "..."
git -c credential.helper=osxkeychain push https://github.com/matthewyao/insurance.git main

# 本地：打包当前 HEAD（不含 gitignore 文件，即不含 runtime.env/data）
git archive --format=tar.gz -o /tmp/insurance-code.tar.gz HEAD
scp -i /Users/yk/MEM/aliyun.pem -P 22 /tmp/insurance-code.tar.gz root@106.15.0.166:/tmp/

# 服务器：解包覆盖并重启服务
ssh -i /Users/yk/MEM/aliyun.pem root@106.15.0.166
cd /workspace/insurance-compliance-rag
tar -xzf /tmp/insurance-code.tar.gz -C /workspace/insurance-compliance-rag
systemctl restart insurance-compliance-rag nginx insurance-compliance-tunnel
```

因为 `git archive` 不含被 `.gitignore` 忽略的文件，解包不会覆盖服务器上的 `open-source-stack/runtime.env`（访问密钥）和 `data/compliance.db`（数据库）。数据库本地与服务器为同一份（3080192 字节），一般无需同步。

## 公网访问与访问密钥

公网访问同时支持 Nginx 直连和 Cloudflare tunnel：

```text
http://106.15.0.166/ -> Nginx :80 -> http://127.0.0.1:8010
https://<当前 tunnel 域名>.trycloudflare.com/ -> http://127.0.0.1:8010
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

- 2026-07-25 新增运营控制台“项目指标”首页并设为登录后的默认页面：展示 valid120 Recall@5、MRR、风险准确率、数据资产与训练规模、定量成果，以及“知识资产—双路召回—Top100 候选池—融合精排—可解释输出”产品技术架构；原风险预警大图及其他功能模块完整保留并顺延。
- 2026-07-12 运营控制台接入真实聚合数据：后端新增 `dashboard_stats()` 与 `/api/stats/dashboard`；`/app` 页面的风险预警大图（KPI/中国地图色阶/地区突增/高发风险/环形图/近期动态）、数据总览、营销案例检查均从 Mock 改为真实数据；月度趋势因缺处罚日期标注为示意。已推送 GitHub main（commit bfc3b3b）并部署到阿里云。
- 后台控制台改版：新增运营控制台 `/app`（预警大图为默认页 + 真实中国地图 33 省 GeoJSON 色阶）、登录/门户页 `/login`。
- 首页视觉升级为参赛汇报版，保留评委可直接操作的验证工作台。
- 修复首页右侧链路示意区域的指标格栅重叠问题：`rank-strip` 从绝对定位改为正常布局流，并优化窄屏缩进。
- 增加访问密钥流程：公网入口先输入密钥，未授权时不能调用真实后台 API，也不能直接打开旧版 HTML 工作台。
- 新增本文件作为后续开发上下文入口。

## 验证清单

访问控制改动后至少检查：

```bash
curl -i http://106.15.0.166/api/health
```

未带密钥时应返回 401。

```bash
curl -i http://106.15.0.166/
```

首页应返回密钥输入界面。

输入正确密钥后检查：

- 首页指标能刷新。
- 案例库能加载。
- 召回验证能返回结果。
- `/api/health` 带 `X-Access-Key` 后返回正常。
- 旧版工作台在未登录时不能直接打开，登录后可打开。
