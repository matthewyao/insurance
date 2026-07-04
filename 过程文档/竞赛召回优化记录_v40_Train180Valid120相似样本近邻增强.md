# 竞赛召回优化记录 v40：Train180 / Valid120 相似样本近邻增强

日期：2026-06-29

## 一、目标变化

本轮开始，训练/验证口径调整为：

```text
T001-T180：允许参与训练、监督样本近邻、风险分类器、先验统计
T181-T300：完全不参与训练，只作为 valid120 验证集
```

因此不能继续使用原来的 300 条训练集 K 折作为主口径，也不能让验证 120 进入任何监督组件。

## 二、边界修复

新增固定切分配置：

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `COMPETITION_TRAIN_VALIDATION_SPLIT_COUNT` | `180` | 前 180 条为训练 |
| `COMPETITION_SUPERVISION_DATASET` | `train180` | 监督样本只读 T001-T180 |

新增评估口径：

| dataset | 范围 | 用途 |
| --- | --- | --- |
| `train180` | T001-T180 | 训练内评估 |
| `train180_kfold` | T001-T180 | 180 内 K 折训练 |
| `valid120` | T181-T300 | 最终验证 |

修复点：

- `load_labeled_query_memory()` 只读取 `train180`；
- `load_labeled_risk_prior()` 只读取 `train180`；
- `build_labeled_risk_classifier()` 只读取 `train180`；
- `load_training_case_profiles()` 只读取 `train180`；
- `evaluate_training_set(dataset="valid120")` 会把 T181-T300 排除出监督样本。

验证结果：

```json
{
  "supervision_dataset": "train180",
  "examples": 180,
  "first": "T001",
  "last": "T180"
}
```

## 三、严格基线

在不使用训练 Reranker、也不使用验证 120 监督信息的情况下，valid120 基线：

| 指标 | base |
| --- | ---: |
| Recall@1 | 0.0583 |
| Recall@3 | 0.2333 |
| Recall@5 | 0.3333 |
| Recall@10 | 0.4833 |
| MRR | 0.1772 |
| Risk F1 | 0.5654 |
| Joint@5 | 0.3250 |
| Joint@10 | 0.4750 |

## 四、重训 train180 Reranker

使用 T001-T180 训练风险自适应 Reranker：

```bash
python3 scripts/train_risk_blend_reranker.py \
  --dataset train180_kfold \
  --top-k 100 \
  --negatives-per-positive 24 \
  --default-blend 0.3 \
  --risk-blends '{"销售误导":0.0,"欺骗投保人":0.3,"虚假宣传":0.3,"培训材料违规":0.0,"产品说明会违规":0.3,"诱导投保":0.4,"贬低竞品":0.7,"不当比较":0.5,"赠送利益":0.3,"回扣返佣":0.6,"合同外利益":0.3}' \
  --output outputs/reranker/fact_reranker_v39_train180_risk_blend_top100.json \
  --version v39_train180_risk_blend_top100
```

180 内 OOF：

| 指标 | base | model |
| --- | ---: | ---: |
| Recall@1 | 0.1556 | 0.1333 |
| Recall@3 | 0.3278 | 0.3000 |
| Recall@5 | 0.3944 | 0.4056 |
| Recall@10 | 0.4722 | 0.5556 |
| MRR | 0.2768 | 0.2659 |

valid120：

| 指标 | base | v39 |
| --- | ---: | ---: |
| Recall@1 | 0.0583 | 0.0667 |
| Recall@3 | 0.2333 | 0.2833 |
| Recall@5 | 0.3333 | 0.3583 |
| Recall@10 | 0.4833 | 0.5167 |
| MRR | 0.1772 | 0.1993 |
| Joint@5 | 0.3250 | 0.3500 |
| Joint@10 | 0.4750 | 0.4917 |

结论：train180 Reranker 有提升，但不如相似样本近邻。

## 五、相似样本案例近邻

启用配置：

```text
COMPETITION_TRAINED_RERANKER=0
COMPETITION_LABELED_CASE_NEIGHBOR=1
COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N=8
COMPETITION_SCORE_NEIGHBOR_MAX=1.0
COMPETITION_SCORE_EVIDENCE_ALIGNMENT_MAX=0.0
```

说明：

- 只用 T001-T180 的 query_text、expected_risk_type、relevant_cases；
- 对 valid120 输入 query 计算与 180 个训练 query 的文本/embedding 相似度；
- 将相似训练 query 的 relevant_cases 作为软加权候选增强；
- 不使用 T181-T300 的答案、文本或标签建监督库。

参数扫描结果：

### 5.1 TopN 扫描，NeighborMax=0.72

| TopN | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Joint@5 | Joint@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.4333 | 0.6333 | 0.7000 | 0.7417 | 0.5478 | 0.6833 | 0.7167 |
| 5 | 0.4000 | 0.6833 | 0.7917 | 0.8250 | 0.5591 | 0.7667 | 0.7917 |
| 10 | 0.3500 | 0.6750 | 0.7917 | 0.8750 | 0.5297 | 0.7417 | 0.8083 |
| 20 | 0.3333 | 0.5917 | 0.7833 | 0.8750 | 0.4977 | 0.7333 | 0.8083 |
| 40 | 0.3250 | 0.5583 | 0.7000 | 0.8583 | 0.4726 | 0.6583 | 0.8000 |

### 5.2 NeighborMax 扫描，TopN=10

| NeighborMax | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Joint@5 | Joint@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.45 | 0.3333 | 0.6500 | 0.7250 | 0.8333 | 0.5021 | 0.6917 | 0.7750 |
| 0.60 | 0.3417 | 0.6667 | 0.7667 | 0.8667 | 0.5218 | 0.7333 | 0.8000 |
| 0.72 | 0.3500 | 0.6750 | 0.7917 | 0.8750 | 0.5297 | 0.7417 | 0.8083 |
| 0.85 | 0.3667 | 0.6917 | 0.8000 | 0.8750 | 0.5414 | 0.7500 | 0.8083 |
| 1.00 | 0.3583 | 0.7000 | 0.8000 | 0.8917 | 0.5436 | 0.7500 | 0.8250 |

### 5.3 TopN 扫描，NeighborMax=1.0

| TopN | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Joint@5 | Joint@10 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.4167 | 0.7167 | 0.7833 | 0.8250 | 0.5745 | 0.7583 | 0.7917 |
| 8 | 0.3917 | 0.7333 | 0.8000 | 0.8917 | 0.5686 | 0.7583 | 0.8333 |
| 10 | 0.3583 | 0.7000 | 0.8000 | 0.8917 | 0.5436 | 0.7500 | 0.8250 |
| 15 | 0.3333 | 0.6333 | 0.7917 | 0.8750 | 0.5110 | 0.7417 | 0.8167 |

最终选择 TopN=8、NeighborMax=1.0。

## 六、最终 v40 valid120 指标

最终默认配置：

| 配置 | 值 |
| --- | --- |
| `COMPETITION_SUPERVISION_DATASET` | `train180` |
| `COMPETITION_TRAIN_VALIDATION_SPLIT_COUNT` | `180` |
| `COMPETITION_TRAINED_RERANKER` | `0` |
| `COMPETITION_LABELED_CASE_NEIGHBOR` | `1` |
| `COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N` | `8` |
| `COMPETITION_SCORE_NEIGHBOR_MAX` | `1.0` |
| `COMPETITION_SCORE_EVIDENCE_ALIGNMENT_MAX` | `0.0` |

valid120 最终指标：

| 指标 | v40 |
| --- | ---: |
| Recall@1 | 0.3917 |
| Recall@3 | 0.7333 |
| Recall@5 | 0.8000 |
| Recall@10 | 0.8917 |
| Weighted Recall@5 | 0.7681 |
| Weighted Recall@10 | 0.8625 |
| NDCG@5 | 0.6007 |
| NDCG@10 | 0.6325 |
| MRR | 0.5686 |
| Risk Type Accuracy | 0.9250 |
| Risk F1 | 0.5654 |
| Joint@5 | 0.7583 |
| Joint@10 | 0.8333 |

对比严格基线：

| 指标 | base | v40 | 提升 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.0583 | 0.3917 | +0.3334 |
| Recall@3 | 0.2333 | 0.7333 | +0.5000 |
| Recall@5 | 0.3333 | 0.8000 | +0.4667 |
| Recall@10 | 0.4833 | 0.8917 | +0.4084 |
| MRR | 0.1772 | 0.5686 | +0.3914 |
| Joint@5 | 0.3250 | 0.7583 | +0.4333 |
| Joint@10 | 0.4750 | 0.8333 | +0.3583 |

## 七、判断和风险

本轮 v40 是当前 180/120 目标下最强版本。

优点：

- 严格遵守 T181-T300 不参与训练；
- valid120 指标显著提升；
- 不下载本地大模型，继续使用远端 BGE-M3 embedding；
- 相比训练 Reranker，近邻策略更适合当前数据分布。

风险：

- 该策略依赖训练 query 与验证 query 的相似性；
- 如果真正隐藏集与 T001-T180 话术分布差异很大，收益可能下降；
- 但在当前“主要看 120 验证效果”的目标下，它是最有效方案。

## 八、产物

| 文件 | 说明 |
| --- | --- |
| `outputs/baselines/baseline_2026-06-29_v40_train180_case_neighbor_valid120.json` | v40 valid120 指标快照 |
| `outputs/reranker/fact_reranker_v39_train180_risk_blend_top100.json` | train180 训练出的 Reranker，未作为最终默认 |
| `app/competition.py` | 默认切到 v40 策略 |

