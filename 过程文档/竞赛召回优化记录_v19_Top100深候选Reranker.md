# 竞赛召回优化记录 v19：Top100 深候选 Reranker

日期：2026-06-28

## 一、本轮背景

v18 的 Top20 reranker 在训练 OOF 上有小幅提升，但封存测试集案例召回仍几乎为 0。继续盲目加规则意义不大，所以本轮先做训练集候选覆盖诊断。

## 二、候选覆盖诊断

只在 300 条训练集上做 K 折诊断，不使用封存测试逐题信息。

| 指标 | 覆盖率 |
| --- | ---: |
| Recall@1 | 0.1433 |
| Recall@3 | 0.3333 |
| Recall@5 | 0.4033 |
| Recall@10 | 0.5033 |
| Recall@20 | 0.6367 |
| Recall@50 | 0.8067 |
| Recall@100 | 0.8900 |

正确案例位置分布：

| 区间 | 数量 |
| --- | ---: |
| 1-10 | 151 |
| 11-20 | 40 |
| 21-50 | 51 |
| 51-100 | 25 |
| Top100 未召回 | 33 |

结论：训练集里正确案例大多能进入 Top100，但大量卡在 11-100 位。当前瓶颈主要是深候选排序，而不是浅层候选池完全缺失。

## 三、实现改动

1. 将 `competition_search` 的返回上限从硬编码 20 改成 `COMPETITION_SEARCH_TOP_K_MAX`，默认 100。
2. 用 `scripts/train_fact_reranker.py --top-k 100` 训练深候选 reranker。
3. 将默认 reranker 切到 `outputs/reranker/fact_reranker_v19_top100.json`。
4. 在召回路径中新增“轻量二阶段 Reranker”说明，便于管理端查看链路。

## 四、v19 OOF 指标

OOF 是本轮最可信的泛化口径。

| 指标 | base | v19 model | 变化 |
| --- | ---: | ---: | ---: |
| Recall@1 | 0.1167 | 0.1300 | +0.0133 |
| Recall@3 | 0.3067 | 0.3167 | +0.0100 |
| Recall@5 | 0.3833 | 0.3900 | +0.0067 |
| Recall@10 | 0.4533 | 0.5167 | +0.0634 |
| MRR | 0.2469 | 0.2632 | +0.0163 |

判断：Top100 训练比 v18 Top20 更贴合问题，尤其对 Recall@10 提升明显。

## 五、运行时训练集指标

服务默认加载全量训练后的 v19 模型，因此该口径偏乐观，只用于确认运行链路。

| 指标 | train_kfold runtime |
| --- | ---: |
| Recall@1 | 0.1333 |
| Recall@3 | 0.3267 |
| Recall@5 | 0.4000 |
| Recall@10 | 0.5200 |
| NDCG@5 | 0.2543 |
| MRR | 0.2536 |
| Risk F1 | 0.6065 |
| Joint@5 | 0.3833 |
| Joint@10 | 0.5033 |

## 六、封存测试聚合

冻结 v19 后只跑一次封存测试聚合，不看逐题细节。

| 指标 | v18 | v19 |
| --- | ---: | ---: |
| Recall@5 | 0.0000 | 0.0050 |
| Recall@10 | 0.0050 | 0.0050 |
| MRR | 0.0005 | 0.0010 |
| Risk F1 | 0.6100 | 0.6100 |
| Joint@5 | 0.0000 | 0.0050 |

判断：封存测试只有极小幅改善，不能说明已经解决隐藏集问题。风险识别稳定，案例 ID 映射仍是核心短板。

## 七、下一步方向

下一步不建议继续只调线性权重，应做更贴合赛题的结构化排序：

1. 结构化召回：把 query 和处罚案例都解析成“违规行为、销售话术、产品要素、承诺/误导点、处罚依据”。
2. 分层匹配：先判风险类型和事实要素，再在同类风险下找相似处罚案例。
3. Pairwise/Listwise reranker：训练模型学习“同一个 query 下哪个候选更像答案”，比 pointwise logistic 更适合排序。
4. 生成式证据打分：对 Top30/Top50 候选生成事实对应解释和相似度分，但仍只用训练集 OOF 验证。

## 八、相关文件

- 核心代码：`app/competition.py`
- 训练脚本：`scripts/train_fact_reranker.py`
- v19 reranker：`outputs/reranker/fact_reranker_v19_top100.json`
- v19 基线：`outputs/baselines/baseline_2026-06-28_v19_top100_reranker.json`
- v19 封存测试聚合：`outputs/baselines/sealed_test_2026-06-28_v19_top100_reranker.json`
