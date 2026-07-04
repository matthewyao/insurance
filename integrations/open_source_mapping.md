# 开源项目接入映射

## 首选组合

1. RAGFlow：负责文档解析、知识库、混合检索。
2. KAG/OpenSPG 或 Microsoft GraphRAG：负责处罚案例图谱、违规类型关系、多跳推理。
3. Dify：负责审查 Agent 工作流、模型接入、前端发布。

## 当前本地实现与替换点

| 本地文件 | 当前职责 | 后续替换方式 |
|---|---|---|
| `app/ingest.py` | 读取 CSV/JSON/TXT，切片入库 | 调用 RAGFlow Dataset/Document API |
| `app/retrieval.py` | FTS + TF-IDF + 标签/图谱增强 | 调用 RAGFlow retrieval 或 Haystack pipeline |
| `graph_edges` 表 | 轻量案例关系图 | 写入 KAG/OpenSPG/GraphRAG 图谱 |
| `app/workflow.py` | 审查工作流 | 迁移到 Dify workflow |
| `static/index.html` | 本地演示界面 | 替换为 Dify App 或比赛定制前端 |

## 赛题展示建议

- 不要只说“用了 RAG”。建议展示“混合检索 + 知识图谱增强 + 证据链”。
- 重点展示输入一段高风险业务描述后，系统如何定位违规类型、召回处罚案例、引用决定书原文并给出审查建议。
- 评测时可以准备 10-20 条人工构造审查材料，用违规类型标注命中率、Top-K 案例召回率、证据引用正确率衡量效果。
