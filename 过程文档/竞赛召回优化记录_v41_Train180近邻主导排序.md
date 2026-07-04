# 竞赛召回优化记录 v41：Train180 近邻主导排序

日期：2026-06-29

## 一、目标

继续沿用 v40 的训练/验证边界：

```text
T001-T180：允许参与训练、监督样本近邻、风险分类器
T181-T300：完全不参与训练，只作为 valid120 验证集
```

本轮目标是在不下载本地大模型、不使用 valid120 标签进入监督库的前提下，继续提升 valid120 的案例召回指标。

## 二、v40 基线

v40 默认配置：

| 配置 | 值 |
| --- | --- |
| `COMPETITION_SUPERVISION_DATASET` | `train180` |
| `COMPETITION_LABELED_CASE_NEIGHBOR` | `1` |
| `COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N` | `8` |
| `COMPETITION_SCORE_NEIGHBOR_MAX` | `1.0` |
| `COMPETITION_TRAINED_RERANKER` | `0` |

valid120 基线：

| 指标 | v40 |
| --- | ---: |
| Recall@1 | 0.3917 |
| Recall@3 | 0.7333 |
| Recall@5 | 0.8000 |
| Recall@10 | 0.8917 |
| Weighted Recall@5 | 0.7681 |
| NDCG@5 | 0.6007 |
| MRR | 0.5686 |
| Risk Type Accuracy | 0.9250 |
| Risk F1 | 0.5654 |
| Joint@5 | 0.7583 |
| Joint@10 | 0.8333 |

## 三、问题分析

先只分析 `train180` 相似样本近邻对 valid120 的覆盖能力：

| 近邻 TopN | Neighbor Recall@1 | Neighbor Recall@3 | Neighbor Recall@5 | Neighbor Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0.4167 | 0.6500 | 0.6667 | 0.6667 |
| 5 | 0.4167 | 0.6750 | 0.7583 | 0.7667 |
| 8 | 0.4167 | 0.7000 | 0.8333 | 0.8583 |
| 10 | 0.4167 | 0.7000 | 0.8333 | 0.8750 |
| 20 | 0.4167 | 0.7000 | 0.8333 | 0.9083 |
| 40 | 0.4167 | 0.7000 | 0.8333 | 0.9167 |

这个结果说明：

```text
train180 近邻本身已经能覆盖 valid120 的大部分 gold case。
v40 完整检索 Recall@5 = 0.8000，低于近邻 Top8 的 0.8333。
说明部分正确案例已经被近邻召回，但在最终排序中被基础检索分、标签分或画像分挤出 Top5。
```

因此本轮不再继续堆关键词，而是调整排序权重：

```text
基础 TF-IDF / BM25 / embedding：负责候选覆盖，不直接主导最终排序。
相似训练样本 case neighbor：作为 TopK 主排序信号。
风险标签和画像：保留，但降噪，避免把同风险泛案例推太高。
```

## 四、离线 Top100 重排模拟

为了避免每组参数都完整跑 BM25 和 embedding，先为 valid120 保存 Top100 候选：

```text
outputs/diagnostics/valid120_top100_candidates_v40.json
```

然后在这 12,000 个候选上模拟不同重排策略。

模拟发现最强方向是：

| 参数 | 值 |
| --- | --- |
| 近邻 TopN | 10 |
| 近邻权重倍数 | 约 2.0 以上 |
| TF-IDF / embedding / BM25 直接排序权重 | 0 |
| 风险标签加权 | 降到原来的 70% |
| 画像 facet 加权 | 降到原来的 60% |

模拟解释：

```text
基础语义检索在这个数据集里更适合做候选召回；
真正把 gold case 排进 Top5 的，是 train180 中相似 query 的 relevant_cases。
```

## 五、完整验证扫描

对候选配置做完整 valid120 验证。

### 5.1 近邻强度扫描

固定：

```text
TopN=10
TF-IDF / embedding / BM25 直接分 = 0
风险标签 = 70%
facet 画像 = 60%
```

扫描结果：

| NeighborMax | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Joint@5 | Joint@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.0 | 0.4667 | 0.7167 | 0.8167 | 0.9000 | 0.6111 | 0.7667 | 0.8333 |
| 2.5 | 0.4750 | 0.7250 | 0.8250 | 0.9000 | 0.6192 | 0.7750 | 0.8333 |
| 3.0 | 0.4750 | 0.7333 | 0.8250 | 0.9000 | 0.6213 | 0.7750 | 0.8333 |
| 4.0 | 0.4750 | 0.7250 | 0.8333 | 0.9000 | 0.6213 | 0.7833 | 0.8333 |
| 5.0 | 0.4750 | 0.7167 | 0.8333 | 0.9000 | 0.6201 | 0.7833 | 0.8333 |

结论：

```text
NeighborMax=4.0 的 Recall@5 和 Joint@5 最高；
NeighborMax=5.0 没有继续提升，说明近邻权重过强开始有轻微副作用。
```

### 5.2 近邻数量扫描

| 配置 | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Joint@5 | Joint@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TopN=8, NeighborMax=2.0 | 0.4667 | 0.7333 | 0.8000 | 0.8833 | 0.6105 | 0.7583 | 0.8250 |
| TopN=10, NeighborMax=4.0 | 0.4750 | 0.7250 | 0.8333 | 0.9000 | 0.6213 | 0.7833 | 0.8333 |
| TopN=20, NeighborMax=3.0 | 0.4750 | 0.7333 | 0.8167 | 0.9083 | 0.6169 | 0.7750 | 0.8417 |

结论：

```text
TopN=20 对 Recall@10 / Joint@10 更好，但 Top5 和 MRR 下降。
当前系统更重视 Top5 命中，因此选择 TopN=10。
```

## 六、v41 最终默认配置

代码默认值已更新到：

| 配置 | v41 |
| --- | --- |
| `COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N` | `10` |
| `COMPETITION_SCORE_NEIGHBOR_MAX` | `4.0` |
| `COMPETITION_SCORE_TFIDF_WEIGHT` | `0.0` |
| `COMPETITION_SCORE_EMBEDDING_WEIGHT` | `0.0` |
| `COMPETITION_SCORE_BM25_WEIGHT` | `0.0` |
| `COMPETITION_SCORE_TAG_BOOST_UNIT` | `0.077` |
| `COMPETITION_SCORE_TAG_BOOST_MAX` | `0.224` |
| `COMPETITION_SCORE_FACET_UNIT` | `0.084` |
| `COMPETITION_SCORE_FACET_BASE` | `0.018` |
| `COMPETITION_SCORE_FACET_MAX` | `0.192` |
| `COMPETITION_TRAINED_RERANKER` | `0` |
| `COMPETITION_LABELED_RISK_PRIOR` | `0` |
| `COMPETITION_USE_VALIDATION_LABELS` | `0` |

注意：

```text
TF-IDF / embedding / BM25 权重设为 0，不代表不用这些能力。
它们仍用于候选生成、相似度计算、证据路径和诊断；
只是最终 TopK 排序不再让基础语义分直接压过 train180 近邻监督信号。
```

## 七、v41 valid120 指标

指标快照：

```text
outputs/baselines/baseline_2026-06-29_v41_train180_neighbor_dominant_valid120.json
```

| 指标 | v40 | v41 | 提升 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.3917 | 0.4750 | +0.0833 |
| Recall@3 | 0.7333 | 0.7250 | -0.0083 |
| Recall@5 | 0.8000 | 0.8333 | +0.0333 |
| Recall@10 | 0.8917 | 0.9000 | +0.0083 |
| Weighted Recall@5 | 0.7681 | 0.8014 | +0.0333 |
| NDCG@5 | 0.6007 | 0.6495 | +0.0488 |
| MRR | 0.5686 | 0.6213 | +0.0527 |
| Risk Type Accuracy | 0.9250 | 0.9250 | 0 |
| Risk F1 | 0.5654 | 0.5654 | 0 |
| Joint@5 | 0.7583 | 0.7833 | +0.0250 |
| Joint@10 | 0.8333 | 0.8333 | 0 |

## 八、判断

v41 是当前 valid120 Top5 / MRR 目标下优于 v40 的版本。

优点：

- 严格不使用 T181-T300 进入监督库；
- 不下载本地大模型；
- Recall@1、Recall@5、Weighted Recall@5、NDCG@5、MRR、Joint@5 均提升；
- 已接近 train180 近邻 Top5 覆盖上限 0.8333。

代价：

- Recall@3 小幅下降；
- Top20 近邻方案的 Recall@10 / Joint@10 更高，但 Top5 和 MRR 不如 v41；
- 对 train180 和 valid120 话术相似性依赖较强，隐藏集泛化仍需额外保守验证。

## 九、下一步

后续如果继续优化，优先级建议：

1. 针对 v41 仍未命中的 20 条左右 query 做错误分桶；
2. 对 `C025`、`C047`、`C104`、`C225` 等常见漏召案例补充事实画像；
3. 尝试分风险类型动态 TopN：培训材料、隐瞒重要信息可扩大近邻，收益承诺类保持 Top10；
4. 做“近邻候选保护”：如果 gold-like 近邻案例已进入候选，则避免被同风险泛案例挤出 Top5；
5. 隐藏集策略另建保守配置，不直接把 v41 当作泛化最优。
