# 竞赛召回优化记录 v18：轻量事实级 Reranker

日期：2026-06-28

## 一、本轮目标

在 v17 的事实单元索引、远端 BGE-M3 embedding、Query 扩展和风险输出 Top3 校准基础上，加入一个轻量二阶段 reranker。

本轮仍遵守隐藏集安全原则：

- 只用 300 条训练集做训练和调参；
- 200 条封存测试集只在版本冻结后跑一次聚合指标；
- 不查看封存测试集逐题答案、错误样本、召回明细；
- 不基于封存测试集结果继续调参数。

## 二、改动内容

新增 `scripts/train_fact_reranker.py`，从训练集构建 Top20 候选样本，训练一个轻量二分类模型：

- 模型：`StandardScaler + LogisticRegression`
- 训练样本：6000 行候选对
- 正样本：195 行
- 输出文件：`outputs/reranker/fact_reranker_v18.json`

模型特征全部来自检索过程的可解释特征，不直接记忆 query 文本或测试答案：

- 原始排序分：`score`、`base_score`、`embedding_score`、`bm25_score`
- 扩展召回分：`query_expansion_score`、`query_expansion_bm25_score`
- 规则增强分：`tag_boost`、`phrase_boost`、`facet_boost`、`fingerprint_boost`
- 证据形态：`fact_unit_evidence_count`、`raw_text_evidence_count`、`risk_profile_evidence_count`
- 命中统计：`matched_facets_count`、`matched_fingerprints_count`、`matched_risk_tags_count`

运行时在 `competition_search` 的重排阶段加载该 JSON 模型，对候选打 `trained_reranker_score` 后重新排序。

## 三、可信评估口径：OOF 交叉验证

这个口径最重要，因为每一折的验证 query 没有参与该折模型训练。

| 指标 | v17/base | v18/model | 变化 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.1167 | 0.1233 | +0.0066 |
| Recall@3 | 0.3067 | 0.3267 | +0.0200 |
| Recall@5 | 0.3833 | 0.3867 | +0.0034 |
| Recall@10 | 0.4533 | 0.4700 | +0.0167 |
| MRR | 0.2394 | 0.2490 | +0.0096 |

判断：reranker 对 Top3、Top10、MRR 有正向作用，但提升幅度有限，说明它主要改善 Top20 内排序，不能解决候选没有召回的问题。

## 四、运行时训练集指标

服务默认加载的是用 300 条训练集全量训练后的 reranker，因此训练集运行时指标会偏乐观，只用于观察线上链路是否生效。

| 指标 | v17 train_kfold | v18 runtime train_kfold |
| --- | ---: | ---: |
| Recall@1 | 0.1167 | 0.1333 |
| Recall@3 | 0.3067 | 0.3367 |
| Recall@5 | 0.3833 | 0.4100 |
| Recall@10 | 0.4567 | 0.5200 |
| NDCG@5 | 0.2387 | 0.2614 |
| MRR | 0.2301 | 0.2589 |
| Risk F1 | 0.6065 | 0.6065 |
| Joint@5 | 0.3667 | 0.3933 |

这里不能简单理解为泛化提升，真正的泛化依据仍以 OOF 为准。

## 五、封存测试集聚合

冻结 v18 后跑一次 200 条封存测试集聚合评估：

| 指标 | v17 | v18 |
| --- | ---: | ---: |
| Recall@5 | 0.0000 | 0.0000 |
| Recall@10 | 0.0100 | 0.0050 |
| MRR | 0.0013 | 0.0005 |
| Risk Precision | 0.5032 | 0.5032 |
| Risk Recall | 0.8817 | 0.8817 |
| Risk F1 | 0.6100 | 0.6100 |
| Joint@10 | 0.0100 | 0.0050 |

判断：风险类型泛化比较稳定，但案例 ID 召回在封存测试上几乎失效。这个结果不能拿来继续调参，只能作为方向判断：问题重心不是“已召回候选里的排序”，而是“训练案例库和封存案例标签之间的覆盖/分布差异”。

## 六、当前水位线

综合看，当前系统有三个层次：

1. 风险类型识别：中等可用，F1 约 0.61，说明风险要素识别链路方向是对的。
2. 训练集案例召回：OOF Recall@5 约 0.3867，Recall@10 约 0.47，具备基础召回能力。
3. 封存测试案例召回：接近不可用，说明不能靠记忆训练案例 ID 或局部相似文本来打最终比赛。

## 七、下一步建议

优先级最高的是候选覆盖诊断，但只能在训练集上做：

- 统计正确 case 是否进入 Top20/Top50/Top100；
- 分风险类型、法规条款、处罚要素看哪些类别覆盖最差；
- 如果 Top100 仍进不来，说明召回通道缺失；如果 Top100 能进但 Top10 进不来，才继续强化 reranker。

第二优先级是结构化召回：

- 从监管处罚案例中抽取“违规行为、销售话术、产品/合同要素、误导点、处罚依据”；
- 将 query 也解析成同样的结构；
- 先按风险要素召回，再按事实相似度排序，减少对表面文字相似的依赖。

第三优先级是生成式辅助判断：

- 对 Top20 候选生成“为什么像/为什么不像”的可解释评分；
- 只使用候选原文、法规条款和 query，不注入答案；
- 先在训练 OOF 上验证，再决定是否接入线上。

## 八、相关文件

- 核心代码：`app/competition.py`
- 训练脚本：`scripts/train_fact_reranker.py`
- reranker 模型：`outputs/reranker/fact_reranker_v18.json`
- v18 基线：`outputs/baselines/baseline_2026-06-28_v18_fact_reranker.json`
- v18 封存测试聚合：`outputs/baselines/sealed_test_2026-06-28_v18_fact_reranker.json`
