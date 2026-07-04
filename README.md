# 保险监管处罚案例知识库与合规审查智能匹配

这是一个面向“基于知识增强检索的保险监管处罚案例知识库构建与合规审查智能匹配”赛题的项目。

项目现在包含两种模式：

1. **真实开源项目模式**：上游 RAGFlow、Dify、KAG/OpenSPG、Microsoft GraphRAG 源码已经放入 `vendor/`，启动脚本在 `open-source-stack/`。
2. **本地 fallback 模式**：在没有 Docker 或没有配置完整模型服务时，使用本项目自带轻量后端跑通导入、检索、审查和演示闭环。

当前本地 fallback 版本实现了一个轻量但完整的闭环：

- RAGFlow 式能力：处罚决定书导入、语义切片、SQLite FTS 全文检索、TF-IDF 语义召回、混合排序。
- KAG/GraphRAG 式能力：从案例字段和标签构建关系边，用风险类型、机构、地区、法规依据、关联案例做知识增强。
- Dify 式能力：把“风险识别 -> 案例召回 -> 证据引用 -> 审查建议”编排成可调用工作流。
- Web 页面：可以导入数据、随机填入审查样例、查看风险等级、相似案例和原文证据。

当前内置模拟样例数据包括：

- 120 条保险监管处罚案例，覆盖销售误导、信息披露、费用套取、理赔、客户信息、反洗钱、数据报送、准备金、互联网营销、回访双录、偿付能力、公司治理等场景。
- 92 条待审查样例材料，其中 60 条为可匹配风险材料，32 条为低匹配或不匹配材料。
- Web 页面“填入样例”按钮每次会随机抽取一条待审查材料。

## 快速启动

### 方式 A：真实开源项目组合

当前机器需要先安装 Docker Desktop。安装后执行：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag/open-source-stack
./check_stack.sh
./start_ragflow.sh
./start_dify.sh
./start_kag_product.sh
```

真实上游源码目录：

```text
/Users/yk/Desktop/insurance-compliance-rag/vendor/ragflow
/Users/yk/Desktop/insurance-compliance-rag/vendor/dify
/Users/yk/Desktop/insurance-compliance-rag/vendor/KAG
/Users/yk/Desktop/insurance-compliance-rag/vendor/graphrag
```

详细说明见：

```text
/Users/yk/Desktop/insurance-compliance-rag/open-source-stack/README.md
```

### 方式 B：本地 fallback 演示

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
python3 -m pip install -r requirements.txt
python3 scripts/generate_sample_assets.py
python3 scripts/import_data.py data/raw/sample_cases.csv --reset
python3 scripts/run_server.py
```

浏览器打开：

```text
http://127.0.0.1:8010
```

## 接入赛题数据

把赛题给的文件放到：

```text
/Users/yk/Desktop/insurance-compliance-rag/data/raw
```

支持格式：

- `.csv`
- `.json`
- `.jsonl`
- `.txt`
- `.md`

推荐字段名如下，中文或英文都可以：

```text
case_id, title, 处罚决定书文号, 被处罚机构, 监管机关, 地区, 处罚日期,
违规类型, 风险标签, 罚款金额, 处罚措施, 处罚依据, 正文, 关联案例
```

导入命令：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
python3 scripts/import_data.py data/raw --reset
```

也可以在 Web 页面里填写路径后点击“导入数据”。

如果要把赛题数据交给 RAGFlow 或 GraphRAG 使用，可以先导出为一案一文档：

```bash
cd /Users/yk/Desktop/insurance-compliance-rag
python3 scripts/export_case_docs.py data/raw outputs/case_docs
```

然后把 `outputs/case_docs` 中的 Markdown 文档上传到 RAGFlow，或作为 GraphRAG 的 input 目录。

## API

健康检查：

```bash
curl http://127.0.0.1:8010/api/health
```

导入数据：

```bash
curl -X POST http://127.0.0.1:8010/api/import \
  -H 'Content-Type: application/json' \
  -d '{"path":"data/raw","reset":true}'
```

合规审查：

```bash
curl -X POST http://127.0.0.1:8010/api/audit \
  -H 'Content-Type: application/json' \
  -d '{"text":"销售人员承诺固定收益，未提示退保损失，并代客户签署风险提示书。","top_k":5}'
```

## 后续增强方向

- 接 RAGFlow：把当前 `app/ingest.py` 的导入流程替换为 RAGFlow 数据集 API，同时保留本地字段标准化。
- 接 KAG/OpenSPG：把 `graph_edges` 写入专业知识图谱，用逻辑推理替代当前轻量关系增强。
- 接 Dify：把 `app/workflow.py` 中的审查流程迁移成 Dify workflow，后端只保留检索和案例证据接口。
- 接大模型：在风险点抽取、法规条款归因、审查意见生成处加入 Qwen、DeepSeek、GPT 或本地模型。
