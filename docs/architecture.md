# 架构说明

## 模块对应关系

| 赛题能力 | 当前实现 | 可替换开源项目 |
|---|---|---|
| 处罚决定书解析与知识库 | `app/ingest.py`、`chunks`、`chunks_fts` | RAGFlow |
| 混合检索与重排序 | `app/retrieval.py` | RAGFlow、Haystack、LlamaIndex |
| 知识增强和案例关系 | `graph_edges`、`graph_reasons` | KAG/OpenSPG、Microsoft GraphRAG |
| 合规审查流程 | `app/workflow.py` | Dify、MaxKB、FastGPT |
| 演示界面/API | `app/server.py`、`static/index.html` | Dify App、Open WebUI |

## 数据流

```mermaid
flowchart LR
  A["赛题数据: 处罚决定书/标签/关联案例"] --> B["字段标准化"]
  B --> C["语义切片"]
  C --> D["全文索引 FTS"]
  C --> E["语义向量 TF-IDF"]
  B --> F["关系边: 案例-标签-机构-法规-关联案例"]
  G["待审查材料"] --> H["风险词和类型识别"]
  H --> I["混合召回"]
  D --> I
  E --> I
  F --> I
  I --> J["相似案例排序"]
  J --> K["风险等级/审查建议/证据链"]
```

## 为什么这样设计

赛题数据约 5 千条，核心难点不是算力规模，而是监管知识结构化、相似处罚事实召回、违规标签匹配和结论可解释。当前系统先用轻量技术把完整链路跑通，比赛冲刺时可以把局部模块替换为更强的开源组件。
