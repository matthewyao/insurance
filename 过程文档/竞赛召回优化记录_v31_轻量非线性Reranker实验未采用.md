# 竞赛召回优化记录 v31：轻量非线性 Reranker 实验未采用

日期：2026-06-28

## 一、本轮目标

在 v29 的风险自适应线性 reranker 之后，尝试轻量非线性模型，验证 88 维结构化特征之间是否存在非线性组合关系。

不下载任何本地大模型，只使用 sklearn 小模型。

## 二、实验模型

脚本：`scripts/train_nonlinear_reranker.py`

对比模型：

- HistGradientBoostingClassifier
- GradientBoostingClassifier
- RandomForestClassifier
- ExtraTreesClassifier

最佳 OOF 模型为 ExtraTrees。

## 三、训练 OOF 指标

| 指标 | v29 | v31 ExtraTrees |
| --- | ---: | ---: |
| Recall@1 | 0.1200 | 0.1967 |
| Recall@3 | 0.3533 | 0.3900 |
| Recall@5 | 0.4633 | 0.4733 |
| Recall@10 | 0.5767 | 0.5933 |
| MRR | 0.2776 | 0.3326 |

OOF 看起来明显更强。

## 四、运行时训练集指标

| 指标 | train_kfold runtime |
| --- | ---: |
| Recall@1 | 0.3167 |
| Recall@3 | 0.4867 |
| Recall@5 | 0.5700 |
| Recall@10 | 0.6567 |
| MRR | 0.4213 |
| Risk F1 | 0.6112 |

训练运行时指标非常高，显示模型学习能力很强。

## 五、封存测试聚合

冻结 v31 后只跑一次聚合评估，不看逐题明细。

| 指标 | v31 |
| --- | ---: |
| Recall@1 | 0.0000 |
| Recall@3 | 0.0000 |
| Recall@5 | 0.0000 |
| Recall@10 | 0.0000 |
| MRR | 0.0000 |
| Risk F1 | 0.6068 |

## 六、结论

v31 不采用。

原因：虽然训练 OOF 和训练运行时指标明显升高，但封存测试聚合全部掉到 0，说明该非线性模型对训练分布的结构化特征存在明显过拟合风险，不适合作为默认提交策略。

当前默认版本回退为 v29。

## 七、相关文件

- 非线性训练脚本：`scripts/train_nonlinear_reranker.py`
- v31 artifact：`outputs/reranker/v31_nonlinear_top100_extra_trees.json`
- v31 joblib：`outputs/reranker/v31_nonlinear_top100_extra_trees.joblib`
- v31 封存测试聚合：`outputs/baselines/sealed_test_2026-06-28_v31_nonlinear_extra_trees.json`
- 当前默认基线：`outputs/baselines/baseline_2026-06-28_v29_risk_blend.json`
