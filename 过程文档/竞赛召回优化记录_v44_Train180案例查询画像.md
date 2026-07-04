# 竞赛召回优化记录 v44：Train180 案例查询画像

日期：2026-06-29

## 一、目标

v43 已经把 valid120 的 Top5 稳定到 0.8417，但 Top1/MRR 仍有空间。本轮目标是在不降低 Recall@5 / Recall@10 的前提下，提高排序质量。

继续遵守边界：

```text
T001-T180：允许参与训练和监督特征
T181-T300：只作为 valid120 验证，不进入训练和监督库
```

## 二、方案

新增“训练案例查询画像”：

```text
按 case_id 聚合 train180 中与该案例相关的 query_text、expected_risk_type、relevance、reason
  -> 得到每个 case 的查询画像文本
  -> 用字符 ngram TF-IDF 建轻量索引
  -> valid query 与每个 case 查询画像计算相似度
  -> 对候选案例补充 case-profile boost
```

它和 v41/v42 的“相似样本案例近邻”不同：

| 信号 | 粒度 | 作用 |
| --- | --- | --- |
| 相似样本案例近邻 | query -> query -> relevant_cases | 找最像的训练 query |
| 案例查询画像 | query -> case profile | 学每个 case 常见问法 |

这个组件只使用 train180，不下载本地大模型。

## 三、默认配置

| 配置 | 值 |
| --- | ---: |
| `COMPETITION_CASE_PROFILE_NEIGHBOR` | `1` |
| `COMPETITION_SCORE_CASE_PROFILE_NEIGHBOR_WEIGHT` | `0.5` |
| `COMPETITION_SCORE_CASE_PROFILE_NEIGHBOR_THRESHOLD` | `0.05` |
| `COMPETITION_SCORE_CASE_PROFILE_TOP_RANK_BONUS` | `0.1` |
| `COMPETITION_CASE_PROFILE_TOP_RANK_BONUS_CUTOFF` | `5` |

选择这个配置的原因：

```text
它能提升 Recall@1、Recall@3、MRR 和 NDCG，同时保持 Recall@5 / Recall@10 不下降。
```

## 四、参数实验

### 4.1 当前采用配置

| 指标 | v43 | v44 |
| --- | ---: | ---: |
| Recall@1 | 0.4917 | 0.5333 |
| Recall@3 | 0.7167 | 0.7417 |
| Recall@5 | 0.8417 | 0.8417 |
| Recall@10 | 0.9000 | 0.9000 |
| Weighted Recall@1 | 0.4750 | 0.5194 |
| Weighted Recall@3 | 0.6917 | 0.7167 |
| NDCG@5 | 0.6589 | 0.6800 |
| MRR | 0.6290 | 0.6559 |
| Joint@1 | 0.4833 | 0.5167 |
| Joint@3 | 0.6917 | 0.7083 |
| Joint@5 | 0.7833 | 0.7833 |

### 4.2 未采用激进配置

测试：

```text
threshold=0
top_bonus=0.2
top_cutoff=10
```

结果：

| 指标 | 激进配置 |
| --- | ---: |
| Recall@1 | 0.5333 |
| Recall@3 | 0.7667 |
| Recall@5 | 0.8417 |
| Recall@10 | 0.8917 |
| MRR | 0.6623 |
| Joint@5 | 0.7917 |

判断：

```text
激进配置 Top3/MRR 更高，但 Recall@10 从 0.9000 降到 0.8917。
当前默认优先保持 Top10 覆盖，因此不采用。
```

### 4.3 未采用 top_bonus=0.15

结果：

| 指标 | top_bonus=0.15 |
| --- | ---: |
| Recall@1 | 0.5500 |
| Recall@3 | 0.7333 |
| Recall@5 | 0.8333 |
| Recall@10 | 0.9000 |
| MRR | 0.6619 |

判断：

```text
Top1 更高，但 Recall@5 从 0.8417 降到 0.8333，不采用。
```

## 五、v44 指标快照

保存位置：

```text
outputs/baselines/baseline_2026-06-29_v44_train180_case_profile_neighbor_valid120.json
```

当前 valid120：

```text
Recall@1  = 0.5333
Recall@3  = 0.7417
Recall@5  = 0.8417
Recall@10 = 0.9000
MRR       = 0.6559
NDCG@5    = 0.6800
Joint@5   = 0.7833
Risk F1   = 0.5654
```

## 六、判断

v44 是当前默认推荐版本。

收益：

- 不降低 Recall@5 / Recall@10；
- 大幅提升 Top1、Top3、MRR、NDCG；
- 不使用 valid120 标签进入监督库；
- 不依赖本地大模型。

后续要继续提升 Recall@5，需要进入更细的案例画像修正或针对 Top6-20 的专项重排，单纯调全局近邻权重收益已经很有限。
