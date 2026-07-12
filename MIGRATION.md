# 迁移方案

记录日期：2026-07-06

完成状态：已于 2026-07-10 迁移到阿里云服务器 `106.15.0.166`。当前入口和运维命令以 `Cloud.md`、`过程文档/部署与公网访问记录.md` 为准，本文其余内容保留为迁移方案与历史记录。

适用场景：当前赛事服务器预计 2026-07-09 到期，后续需要把保险合规智能检索 Web 项目迁移到新的服务器。

## 1. 当前结论

项目已经在本地 Git 仓库中：

```text
/Users/yk/Desktop/insurance-compliance-rag
```

当前 Git 远端：

```text
git@github.com:matthewyao/insurance.git
```

当前部署目录：

```text
/workspace/insurance-compliance-rag
```

当前公网入口：

```text
https://left-solved-arranged-stylus.trycloudflare.com/
```

当前公网入口由 Cloudflare Quick Tunnel 转发到服务器内网：

```text
https://left-solved-arranged-stylus.trycloudflare.com/ -> http://127.0.0.1:8010
```

## 2. 迁移目标

推荐目标是迁移“轻量 fallback 演示版”：

- FastAPI 后端。
- 当前参赛汇报版首页。
- 访问密钥保护。
- 竞赛检索、案例库、评测、提交文件生成等当前 Web 工作台能力。
- 当前已导入数据或可重新导入的数据源。

不建议把完整 RAGFlow、Dify、KAG/OpenSPG、GraphRAG vendor 开源栈作为本次主迁移目标。原因：

- 当前 Web 演示不依赖这些服务实时运行。
- `vendor/` 体积较大，且完整开源栈通常依赖 Docker。
- 新服务器环境未知，先保证演示可访问和 API 可用更稳。

## 3. 迁移前必须固化的内容

迁移前先在本地确认：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
git status --short
```

截至 2026-07-06，以下改动尚未提交，迁移前需要确认并固化：

```text
M .env.example
M app/config.py
M app/server.py
M static/index.html
?? Cloud.md
?? MIGRATION.md
?? project_slides.html
?? 过程文档/部署与公网访问记录.md
```

建议先提交代码与文档：

```bash
git add .env.example app/config.py app/server.py static/index.html Cloud.md MIGRATION.md 过程文档/部署与公网访问记录.md
git commit -m "Add deployment access control and migration docs"
git push origin main
```

`project_slides.html` 是否提交需要单独确认。如果它只是临时展示文件，可以不放进迁移主包。

## 4. 不能只靠 Git 的内容

这些目录或文件被 `.gitignore` 忽略，不能只依赖 Git：

```text
data/
open-source-stack/
vendor/
work/
logs/
测试集/raw_pdfs/
测试集/raw_text/
```

其中迁移当前 Web 演示最关键的是：

```text
open-source-stack/runtime.env
data/compliance.db
```

`open-source-stack/runtime.env` 里保存 `APP_ACCESS_KEY` 等运行配置，不能提交到 Git。迁移时只通过安全渠道复制到新服务器。

## 5. 推荐迁移包

推荐把迁移包拆成两层。

### 5.1 Git 代码层

从 GitHub 恢复：

```bash
git clone git@github.com:matthewyao/insurance.git insurance-compliance-rag
cd insurance-compliance-rag
```

如果新服务器没有 GitHub SSH 权限，也可以从本地打包：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
git archive --format=tar.gz -o insurance-compliance-rag-code.tar.gz HEAD
```

### 5.2 运行态层

在本地生成运行态备份目录：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
mkdir -p migration_bundle/runtime
cp open-source-stack/runtime.env migration_bundle/runtime/runtime.env
cp data/compliance.db migration_bundle/runtime/compliance.db
```

打包运行态：

```bash
tar -czf insurance-compliance-rag-runtime.tar.gz -C migration_bundle runtime
```

注意：这个运行态包包含访问密钥，不要提交到 Git，不要发到公开 issue。

## 6. 新服务器恢复步骤

以下假设新服务器工作目录仍是 `/workspace`。

### 6.1 准备代码

方式 A：Git 恢复。

```bash
cd /workspace
git clone git@github.com:matthewyao/insurance.git insurance-compliance-rag
cd /workspace/insurance-compliance-rag
```

方式 B：tar 包恢复。

```bash
cd /workspace
mkdir -p insurance-compliance-rag
tar -xzf insurance-compliance-rag-code.tar.gz -C insurance-compliance-rag
cd /workspace/insurance-compliance-rag
```

### 6.2 安装依赖

推荐安装到项目内 `.deps`，避免污染系统 Python：

```bash
cd /workspace/insurance-compliance-rag
python3 -m pip install --target .deps -r requirements.txt
```

最低依赖：

```text
fastapi
uvicorn
pydantic
scikit-learn
numpy
```

### 6.3 恢复运行配置和数据

```bash
cd /workspace/insurance-compliance-rag
mkdir -p open-source-stack data logs
tar -xzf /workspace/insurance-compliance-rag-runtime.tar.gz -C /workspace/insurance-compliance-rag
cp runtime/runtime.env open-source-stack/runtime.env
cp runtime/compliance.db data/compliance.db
```

如果没有 `data/compliance.db`，也可以重新导入数据，但耗时会更长，并且需要确认数据源完整。

### 6.4 启动 Web 服务

```bash
cd /workspace/insurance-compliance-rag

APP_ACCESS_KEY="$(grep '^APP_ACCESS_KEY=' open-source-stack/runtime.env | cut -d= -f2-)"

PYTHONPATH=/workspace/insurance-compliance-rag/.deps \
APP_HOST=0.0.0.0 \
APP_PORT=8010 \
APP_ACCESS_KEY="$APP_ACCESS_KEY" \
nohup python3 scripts/run_server.py > logs/server-8010.out.log 2> logs/server-8010.err.log &

echo $! > server.pid
```

本机验证：

```bash
curl -i http://127.0.0.1:8010/
curl -i http://127.0.0.1:8010/api/health
curl -i -H "X-Access-Key: $APP_ACCESS_KEY" http://127.0.0.1:8010/api/health
```

预期：

- `/` 返回 200，显示访问密钥入口。
- `/api/health` 不带密钥返回 401。
- `/api/health` 带 `X-Access-Key` 返回 200。

## 7. 公网访问恢复

如果新服务器仍然不开放 `8010` 公网端口，继续使用 Cloudflare Quick Tunnel。

安装或复用 `cloudflared`：

```bash
cd /workspace
wget -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
chmod +x cloudflared
```

启动 tunnel：

```bash
cd /workspace
nohup /workspace/cloudflared tunnel --url http://127.0.0.1:8010 --no-autoupdate > /workspace/cloudflared.log 2>&1 &
echo $! > /workspace/cloudflared.pid
sleep 5
grep -Eo 'https://[-a-zA-Z0-9.]+\.trycloudflare\.com' /workspace/cloudflared.log | tail -1
```

注意：Quick Tunnel 域名大概率会变。拿到新域名后需要更新：

- `Cloud.md` 的当前线上演示域名。
- `过程文档/部署与公网访问记录.md`。
- Multica issue metadata 的 `deploy_url`。

## 8. 新服务器验收清单

公网验证：

```bash
curl -i <NEW_DEPLOY_URL>/
curl -i <NEW_DEPLOY_URL>/api/health
curl -i -H "X-Access-Key: $APP_ACCESS_KEY" <NEW_DEPLOY_URL>/api/health
```

页面验证：

- 首页出现访问密钥输入界面。
- 输入密钥后能进入工作台。
- 首页指标能刷新。
- 案例库能加载。
- 召回验证能返回结果。
- 旧版工作台未登录不能直接打开。

服务状态验证：

```bash
cd /workspace/insurance-compliance-rag
pgrep -af 'scripts/run_server.py|uvicorn'
tail -80 logs/server-8010.err.log
tail -80 /workspace/cloudflared.log
```

## 9. 成本预估

轻量 fallback 演示版迁移：

```text
30-60 分钟
```

适用于新服务器已有 Python、pip、基础网络可用的情况。

如果需要重新安装依赖、重新导入数据、排查网络：

```text
1-2 小时
```

完整开源栈迁移，包括 RAGFlow、Dify、KAG/OpenSPG、GraphRAG：

```text
半天到 1 天以上
```

并且要求新服务器支持 Docker 或相应服务部署条件，不建议作为本次换服务器的第一优先级。

## 10. 风险和约束

- 当前服务器到期后无法再从旧服务器补拿文件，必须提前保留本地 Git 和运行态包。
- 访问密钥、Jupyter 密码、服务器密码不能进入 Git。
- Quick Tunnel URL 不稳定，迁移后大概率变化。
- 如果新服务器只开放 Jupyter 端口，公网 Web 仍需 Cloudflare tunnel 或主办方端口映射。
- 如果新服务器不能访问 GitHub 或 PyPI，需要提前准备离线代码包和依赖包。

## 11. 建议确认项

迁移前需要确认：

1. 本次迁移是否只迁轻量 fallback 演示版。
2. 是否把当前本地改动提交并推送到 GitHub。
3. 是否需要把 `project_slides.html` 纳入迁移包。
4. 新服务器是否能访问 GitHub、PyPI、Cloudflare。
5. 新服务器是否仍使用 `/workspace/insurance-compliance-rag` 作为部署目录。

确认后可以继续补自动化脚本：

- `scripts/package_migration.sh`
- `scripts/bootstrap_server.sh`
- `scripts/start_cloudflare_tunnel.sh`
