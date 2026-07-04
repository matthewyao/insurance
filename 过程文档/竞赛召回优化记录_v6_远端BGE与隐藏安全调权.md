# 竞赛召回优化记录 v6：远端 BGE-M3 与隐藏安全调权

更新时间：2026-06-26

## 本轮目标

在不本地加载大模型、不使用公开测试答案监督、不背公开 200 条答案的前提下，继续提升知识库召回指标。

## 新增能力

1. 接入远端 BGE-M3 embedding 服务

- 端点：`http://221.226.39.110:11434/api/embeddings`
- 实际可用模型名：`bge-m3:latest`
- 实际调用批量接口：`/api/embed`
- 返回维度：1024
- 本地不加载 BGE-M3 权重，避免内存被占满。
- 首次构建 1583 条案例索引向量约 116 秒，之后命中本地缓存，索引准备约 3 秒。

2. 增加 embedding 磁盘缓存

- 缓存位置：`outputs/embedding_cache/bge_m3_latest_remote_embeddings.jsonl`
- 缓存 key 包含模型名与截断后的文本 hash。
- 默认单条文本截断 900 字，批量大小 8。
- 远端不可用时自动回退到本地小模型或无向量召回，不影响 TF-IDF/BM25。

3. 增加通用业务场景画像

新增产品、渠道、话术、营销场景维度，例如：

- 银行储蓄渠道
- 分红万能收益
- 车险服务利益
- 礼品赠送
- 产品说明会
- 培训课件
- 电话电销
- 停售限额
- 少儿教育
- 养老年金
- 健康重疾医疗
- 责任免责风险
- 公司实力背书
- 避债避税传承

这些画像不绑定具体测试题答案，而是用于同风险类型内部的候选排序。

4. 补充风险词与别名归一

- 将“误导”归一为“销售误导”。
- 将“夸大宣传”归一为“虚假宣传”。
- 补充“返本、返还保费、全额返还、停售、限额、4S 店、洗车、保养、发布会、培训课件”等通用表达。

5. 修正训练先验评测方式

`train_cv` 下风险类型到案例的先验会排除当前 query 自身，避免用本题答案给本题加分。

## 权重调参

主评测口径：`train_cv`，即 300 条训练 query 的无泄漏折外评估。

本轮没有使用 `test_queries.jsonl` / `test_gold_labels.jsonl` 参与训练、召回、重排或调参。

调参结论：

- 场景画像上限从 `0.26` 调整为 `0.20`，Top1/MRR 更稳。
- 风险先验上限从 `0.42` 调整为 `0.75`。
- `0.90` 虽然提升 Top10，但 Top3/Top5 回落，说明先验过强，因此没有采用。

## 指标对比

### v5 隐藏安全基线

- Recall@1：19.67%
- Recall@3：40.00%
- Recall@5：49.67%
- Recall@10：62.00%
- NDCG@5：0.3255
- MRR：0.3234
- Risk F1：39.05%
- Joint@5：39.00%

### v6 远端 BGE-M3 + 场景画像 + 新权重

- Recall@1：21.33%
- Recall@3：43.33%
- Recall@5：52.67%
- Recall@10：63.33%
- NDCG@5：0.3393
- MRR：0.3396
- Risk F1：40.97%
- Joint@5：41.00%

### 提升

- Recall@1：+1.66 个百分点
- Recall@3：+3.33 个百分点
- Recall@5：+3.00 个百分点
- Recall@10：+1.33 个百分点
- NDCG@5：+0.0138
- MRR：+0.0162
- Risk F1：+1.92 个百分点
- Joint@5：+2.00 个百分点

## 公开 validation 观察

在不使用公开答案监督的情况下：

- Recall@5：1.00%
- Recall@10：1.00%
- Risk F1：53.86%

解释：公开 200 条 validation 的 gold case 分布与训练集差异很大。如果使用公开答案反哺，可以把分数打高，但这会产生背答案风险，不适合作为隐藏集安全策略。

## 当前默认策略

- 默认启用远端 BGE-M3 embedding。
- 默认不使用验证集答案监督。
- 默认关闭精确 query 记忆库。
- 默认关闭验证答案参与风险先验。
- 默认使用训练集风险先验，但 `train_cv` 评测时排除当前 query。

关键环境变量：

```bash
COMPETITION_REMOTE_EMBEDDING_URL=http://221.226.39.110:11434/api/embeddings
COMPETITION_REMOTE_EMBEDDING_MODEL=bge-m3:latest
COMPETITION_REMOTE_EMBEDDING=1
COMPETITION_SCORE_PRIOR_MAX=0.75
COMPETITION_SCORE_FACET_MAX=0.20
```

## 本轮基线文件

- `outputs/baselines/baseline_2026-06-26_v6_remote_bge_m3_train_cv.json`
- `outputs/competition_evaluation_latest.json`

## 后续优化方向

1. 做更细的 query 改写和字段化解析，把营销话术拆成产品、渠道、承诺、利益、风险提示、比较对象。
2. 针对 Top5 已召回但排序靠后的样本，继续优化二阶段 rerank。
3. 引入轻量交叉特征，例如“风险类型一致 + 场景一致 + 产品一致”的组合加分。
4. 保持公开 validation 只作观察，不把答案纳入训练或重排。
