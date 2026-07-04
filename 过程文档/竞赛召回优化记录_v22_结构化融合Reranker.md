# 竞赛召回优化记录 v22：结构化融合 Reranker

日期：2026-06-28

## 一、本轮目标

在 v21 的 pointwise + pairwise 融合 reranker 基础上，补足一个明显的信息损失：旧特征只知道命中了几个 facet、fingerprint、risk，但不知道具体命中了哪一个。

例如“产品:车险服务”和“产品:银行储蓄”都只是 1 个 fingerprint，但它们对应的案例集合差别很大。v22 将这些具体命中项作为结构化特征加入排序模型。

## 二、实现改动

新增 66 个结构化命中特征：

- 19 个 facet 具体命中特征；
- 21 个 fingerprint 具体命中特征；
- 26 个 risk 具体命中特征。

reranker 总特征数从 22 个提升到 88 个。

训练方式沿用 v21：

- Top100 深候选；
- pointwise logistic 学候选相关性；
- pairwise logistic 学同一 query 下正例优于负例；
- OOF 扫描融合权重；
- 最佳 pairwise blend 为 0.4。

## 三、OOF 评估

OOF 是本轮可信指标，每一折验证 query 不参与该折训练。

| 指标 | base | v21 | v22 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.1167 | 0.1333 | 0.1300 |
| Recall@3 | 0.3067 | 0.3200 | 0.3333 |
| Recall@5 | 0.3833 | 0.4000 | 0.4233 |
| Recall@10 | 0.4533 | 0.5267 | 0.5500 |
| MRR | 0.2469 | 0.2670 | 0.2761 |

判断：v22 是当前训练 OOF 最强版本。相对 base，Recall@5 提升 4.00 个点，Recall@10 提升 9.67 个点。

## 四、运行时训练集指标

服务加载全量训练后的 v22 模型，指标偏乐观，只用于确认链路有效。

| 指标 | train_kfold runtime |
| --- | ---: |
| Recall@1 | 0.1433 |
| Recall@3 | 0.3633 |
| Recall@5 | 0.4600 |
| Recall@10 | 0.5833 |
| NDCG@5 | 0.2864 |
| MRR | 0.2815 |
| Risk F1 | 0.6065 |
| Joint@5 | 0.4400 |
| Joint@10 | 0.5633 |

## 五、封存测试聚合

冻结 v22 后只跑一次封存测试聚合，不看逐题明细。

| 指标 | v22 |
| --- | ---: |
| Recall@1 | 0.0000 |
| Recall@3 | 0.0000 |
| Recall@5 | 0.0000 |
| Recall@10 | 0.0100 |
| MRR | 0.0013 |
| Risk F1 | 0.6100 |
| Joint@10 | 0.0100 |

结论：风险识别稳定，但封存测试的案例 ID 召回仍然非常低。这个结果只能说明跨分布 case_id 映射还没有解决，不能用封存测试逐题结果继续反向调参。

## 六、当前判断

目前可确定的进展：

1. Top100 深候选覆盖在训练集上足够高，排序优化有价值。
2. pointwise + pairwise 融合优于单纯 pointwise。
3. 具体结构化命中特征优于只用命中数量。
4. 封存测试仍暴露出训练集/测试集案例标签分布差异，最终还需要更强的结构化召回或案例映射策略。

## 七、下一步

继续优化应优先做训练集内诊断，不使用封存测试逐题信息：

1. 分风险类型统计 OOF Recall@10/Top100 覆盖，定位最差风险类别。
2. 对 Top100 未覆盖的训练 query，分析是风险识别错、事实要素抽取缺失，还是案例库文本缺少对应事实。
3. 将法规条款、处罚依据、处罚行为、销售渠道做更强结构化索引。
4. 评估轻量非线性 reranker，但必须保持可复现 OOF，不下载大模型。

## 八、相关文件

- 核心代码：`app/competition.py`
- pointwise 训练脚本：`scripts/train_fact_reranker.py`
- pairwise 训练脚本：`scripts/train_pairwise_reranker.py`
- 融合训练脚本：`scripts/train_ensemble_reranker.py`
- v22 reranker：`outputs/reranker/fact_reranker_v22_structured_ensemble_top100.json`
- v22 基线：`outputs/baselines/baseline_2026-06-28_v22_structured_ensemble.json`
- v22 封存测试聚合：`outputs/baselines/sealed_test_2026-06-28_v22_structured_ensemble.json`
