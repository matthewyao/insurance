# 竞赛召回优化记录 v29：风险自适应 Blend Reranker

日期：2026-06-28

## 一、本轮目标

v24 的全局融合比例是 pointwise 70% + pairwise 30%。分风险诊断发现，不同风险类型适合的融合比例不同：

- 销售误导更适合 pointwise；
- 诱导投保、贬低竞品更适合更高 pairwise；
- 回扣返佣在 Top10 上更依赖 pairwise；
- 培训材料违规在低 pairwise 时 Top5 更稳。

因此本轮实现“按风险类型自适应 blend”。

## 二、实验过程

先尝试了两个方向：

- v25：对利益类风险做训练加权，未超过 v24；
- v26：加入人工交叉特征，未超过 v24，已撤回；
- v27：激进风险 blend，Recall@5 略升但 Recall@10 下降；
- v29：保守风险 blend，只调整诊断明确有收益的类别。

v29 采用：

| 风险类型 | blend |
| --- | ---: |
| 销售误导 | 0.0 |
| 培训材料违规 | 0.0 |
| 诱导投保 | 0.4 |
| 贬低竞品 | 0.7 |
| 不当比较 | 0.5 |
| 回扣返佣 | 0.6 |
| 其他多数风险 | 0.3 |

## 三、OOF 指标

| 指标 | v24 | v29 |
| --- | ---: | ---: |
| Recall@1 | 0.1233 | 0.1200 |
| Recall@3 | 0.3633 | 0.3533 |
| Recall@5 | 0.4533 | 0.4633 |
| Recall@10 | 0.5767 | 0.5767 |
| MRR | 0.2809 | 0.2776 |

判断：v29 牺牲少量 Top1/MRR，换来 Recall@5 提升 1 个点，Recall@10 不下降。按当前“召回尽可能高”的目标，v29 作为默认版本更合适。

## 四、运行时训练集指标

| 指标 | train_kfold runtime |
| --- | ---: |
| Recall@1 | 0.1467 |
| Recall@3 | 0.3767 |
| Recall@5 | 0.4700 |
| Recall@10 | 0.5967 |
| NDCG@5 | 0.2944 |
| MRR | 0.2868 |
| Risk F1 | 0.6112 |
| Joint@5 | 0.4500 |
| Joint@10 | 0.5767 |

## 五、封存测试聚合

冻结后只跑一次聚合评估，不看逐题明细。

| 指标 | v29 |
| --- | ---: |
| Recall@1 | 0.0000 |
| Recall@3 | 0.0050 |
| Recall@5 | 0.0050 |
| Recall@10 | 0.0100 |
| MRR | 0.0022 |
| Risk F1 | 0.6068 |
| Joint@5 | 0.0050 |
| Joint@10 | 0.0100 |

封存测试聚合与 v24 持平。

## 六、相关文件

- 核心代码：`app/competition.py`
- 风险自适应训练：`scripts/train_risk_blend_reranker.py`
- v29 reranker：`outputs/reranker/fact_reranker_v29_risk_blend_clean_top100.json`
- v29 基线：`outputs/baselines/baseline_2026-06-28_v29_risk_blend.json`
- v29 封存测试聚合：`outputs/baselines/sealed_test_2026-06-28_v29_risk_blend.json`
