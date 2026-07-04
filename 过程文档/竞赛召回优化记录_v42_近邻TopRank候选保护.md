# 竞赛召回优化记录 v42：近邻 TopRank 候选保护

日期：2026-06-29

## 一、目标

在 v41 的 Train180 近邻主导排序基础上继续优化 valid120。

边界保持不变：

```text
T001-T180：允许参与训练、风险分类器、相似样本近邻
T181-T300：只做 valid120 验证，不进入训练和监督库
```

## 二、v41 状态

v41 已经把排序重心从基础语义分调整为相似样本案例近邻：

| 指标 | v41 |
| --- | ---: |
| Recall@1 | 0.4750 |
| Recall@5 | 0.8333 |
| Recall@10 | 0.9000 |
| Weighted Recall@5 | 0.8014 |
| NDCG@5 | 0.6495 |
| MRR | 0.6213 |
| Joint@5 | 0.7833 |

剩余问题主要是：

```text
部分 gold case 已经被 train180 近邻强支持，但在最终排序里被同风险泛案例挤到第 6 名附近。
```

这类问题不适合继续全局加大近邻权重，因为近邻权重过强会让 Top3 排序变粗。

## 三、候选保护方案

新增一个很小的候选保护分：

```text
在候选池内，按 neighbor_boost 排序。
如果某个案例位于 neighbor_boost Top3，则额外加 0.05。
```

新增配置：

| 配置 | 默认值 | 说明 |
| --- | ---: | --- |
| `COMPETITION_SCORE_NEIGHBOR_TOP_RANK_BONUS` | `0.05` | 近邻 TopRank 保护分 |
| `COMPETITION_NEIGHBOR_TOP_RANK_BONUS_CUTOFF` | `3` | 只保护近邻排名前 3 的候选 |

设计原则：

- 只保护已有相似样本支持的候选；
- 分值很小，不改变整体排序框架；
- 主要解决 Top5 边缘的候选挤出问题；
- 不引入 valid120 标签到监督库。

## 四、验证结果

v42 指标快照：

```text
outputs/baselines/baseline_2026-06-29_v42_train180_neighbor_rank_protection_valid120.json
```

| 指标 | v41 | v42 | 提升 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.4750 | 0.4833 | +0.0083 |
| Recall@3 | 0.7250 | 0.7250 | 0 |
| Recall@5 | 0.8333 | 0.8417 | +0.0084 |
| Recall@10 | 0.9000 | 0.9000 | 0 |
| Weighted Recall@5 | 0.8014 | 0.8097 | +0.0083 |
| NDCG@5 | 0.6495 | 0.6564 | +0.0069 |
| MRR | 0.6213 | 0.6261 | +0.0048 |
| Risk Type Accuracy | 0.9250 | 0.9250 | 0 |
| Risk F1 | 0.5654 | 0.5654 | 0 |
| Joint@5 | 0.7833 | 0.7833 | 0 |

结论：

```text
v42 对 Recall@1、Recall@5、Weighted Recall@5、NDCG@5、MRR 都有小幅稳定提升。
风险类型指标不变，说明本轮优化只影响案例排序。
```

## 五、宽近邻实验，暂不默认采用

同时实验了一个动态宽近邻方案：

```text
当预测风险命中某些边界更散的风险时，把 case neighbor 从 Top10 放宽到 Top80。
```

离线模拟显示：

| 方案 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: |
| Top10 + 候选保护 | 0.8417 | 0.9000 | 0.6300 左右 |
| 风险动态 Top80 | 0.8500 | 0.9250 | 0.6330 左右 |

但完整链路验证没有复现 Top5 收益：

| 方案 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: |
| 默认 v42 | 0.8417 | 0.9000 | 0.6261 |
| 动态宽近邻 | 0.8250 | 0.9167 | 0.6239 |

判断：

```text
动态宽近邻有助于 Top10，但会损伤 Top5 和 MRR。
当前目标更重视 Top5 和排序质量，因此不作为默认策略。
```

代码中保留配置开关：

| 配置 | 默认值 |
| --- | --- |
| `COMPETITION_LABELED_CASE_NEIGHBOR_WIDE_TOP_N` | `80` |
| `COMPETITION_WIDE_NEIGHBOR_RISKS` | 空 |

需要实验 Top10 优先版本时，可通过环境变量打开。

## 六、当前默认配置

v42 默认：

| 配置 | 值 |
| --- | --- |
| `COMPETITION_SUPERVISION_DATASET` | `train180` |
| `COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N` | `10` |
| `COMPETITION_SCORE_NEIGHBOR_MAX` | `4.0` |
| `COMPETITION_SCORE_NEIGHBOR_TOP_RANK_BONUS` | `0.05` |
| `COMPETITION_NEIGHBOR_TOP_RANK_BONUS_CUTOFF` | `3` |
| `COMPETITION_WIDE_NEIGHBOR_RISKS` | 空 |
| `COMPETITION_TRAINED_RERANKER` | `0` |
| `COMPETITION_USE_VALIDATION_LABELS` | `0` |

## 七、下一步

如果继续优化，建议只做两类事情：

1. 对 Top10 已命中但 Top5 未命中的样本做“同风险泛案例抑制”，尤其是 C025、C072、C081、C202 这类泛收益/销售误导案例。
2. 对 Top10 仍未命中的样本做案例画像补召回，重点关注 C104、C047、C110、C132、C225 等案例。

不要继续盲目加大近邻权重；v42 已经接近当前 train180 近邻在 valid120 上的 Top5 覆盖上限。
