#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("COMPETITION_TRAINED_RERANKER", "0")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from app.competition import DEFAULT_COMPETITION_DIR, RERANKER_FEATURE_NAMES
from scripts.train_fact_reranker import build_training_rows, metrics, row_training_weight


def pairwise_rows(
    rows: list[dict],
    negatives_per_positive: int,
    seed: int,
    risk_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_query[row["query_id"]].append(row)
    X: list[list[float]] = []
    y: list[int] = []
    sample_weights: list[float] = []
    for candidates in by_query.values():
        positives = [row for row in candidates if row["label"]]
        negatives = [row for row in candidates if not row["label"]]
        if not positives or not negatives:
            continue
        hard_negatives = sorted(negatives, key=lambda row: row["base_rank"])[: max(negatives_per_positive * 3, 10)]
        for positive in positives:
            sampled = hard_negatives
            if len(sampled) > negatives_per_positive:
                indices = rng.choice(len(sampled), size=negatives_per_positive, replace=False)
                sampled = [sampled[int(index)] for index in indices]
            for negative in sampled:
                diff = [float(a) - float(b) for a, b in zip(positive["features"], negative["features"])]
                weight = row_training_weight(positive, risk_weights)
                X.append(diff)
                y.append(1)
                sample_weights.append(weight)
                X.append([-value for value in diff])
                y.append(0)
                sample_weights.append(weight)
    weights = np.asarray(sample_weights, dtype=float) if risk_weights else None
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), weights


def train_pairwise_model(
    rows: list[dict],
    negatives_per_positive: int,
    seed: int,
    risk_weights: dict[str, float] | None = None,
) -> dict:
    X, y, sample_weight = pairwise_rows(rows, negatives_per_positive, seed, risk_weights)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    classifier = LogisticRegression(max_iter=1000, C=0.2, solver="liblinear")
    classifier.fit(X_scaled, y, sample_weight=sample_weight)
    # For ranking candidates, decision(pos-neg) = w * (pos-neg) + constant.
    # The constant does not affect per-query ordering, so export feature weights in
    # the original candidate feature space and use identity scaling at inference.
    weights = classifier.coef_[0] / np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    return {
        "coef": [float(value) for value in weights],
        "intercept": 0.0,
        "pairwise_rows": int(len(y)),
        "positive_pair_rows": int(y.sum()),
    }


def evaluate_oof_pairwise(
    rows: list[dict],
    negatives_per_positive: int,
    seed: int,
    risk_weights: dict[str, float] | None = None,
) -> dict:
    predicted = []
    for fold in sorted({row["fold"] for row in rows}):
        train_rows = [row for row in rows if row["fold"] != fold]
        test_rows = [row for row in rows if row["fold"] == fold]
        model = train_pairwise_model(train_rows, negatives_per_positive, seed + fold, risk_weights)
        weights = model["coef"]
        for row in test_rows:
            item = dict(row)
            item["model_score"] = float(sum(float(value) * weight for value, weight in zip(row["features"], weights)))
            predicted.append(item)
    return {
        "base": metrics(predicted, "base_rank_score"),
        "model": metrics(predicted, "model_score"),
    }


def export_model(
    rows: list[dict],
    output_path: str | Path,
    version: str,
    top_k: int,
    negatives_per_positive: int,
    seed: int,
    oof: dict,
    risk_weights: dict[str, float] | None = None,
) -> dict:
    model = train_pairwise_model(rows, negatives_per_positive, seed, risk_weights)
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": version,
        "candidate_top_k": top_k,
        "model_type": "pairwise_logistic_linear_scorer",
        "feature_names": RERANKER_FEATURE_NAMES,
        "mean": [0.0 for _ in RERANKER_FEATURE_NAMES],
        "scale": [1.0 for _ in RERANKER_FEATURE_NAMES],
        "coef": model["coef"],
        "intercept": model["intercept"],
        "training_rows": len(rows),
        "positive_rows": int(sum(row["label"] for row in rows)),
        "pairwise_rows": model["pairwise_rows"],
        "positive_pair_rows": model["positive_pair_rows"],
        "negatives_per_positive": negatives_per_positive,
        "risk_weights": risk_weights or {},
        "oof_metrics": oof,
    }
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(output), "artifact": artifact}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 pairwise 深候选 reranker")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--top-k", type=int, default=100, help="每个 query 的候选数")
    parser.add_argument("--dataset", default="train_kfold", help="训练 query 口径，如 train_kfold / train180_kfold")
    parser.add_argument("--negatives-per-positive", type=int, default=24, help="每个正例采样的 hard negatives 数")
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--output", default="outputs/reranker/fact_reranker_v20_pairwise_top100.json")
    parser.add_argument("--version", default="v20_pairwise_reranker_top100")
    parser.add_argument("--risk-weights", default="", help="JSON 风险类型训练权重")
    args = parser.parse_args()

    rows = build_training_rows(args.data_dir, args.top_k, dataset=args.dataset)
    risk_weights = json.loads(args.risk_weights) if args.risk_weights else None
    oof = evaluate_oof_pairwise(rows, args.negatives_per_positive, args.seed, risk_weights)
    result = export_model(rows, args.output, args.version, args.top_k, args.negatives_per_positive, args.seed, oof, risk_weights)
    print(json.dumps({"path": result["path"], "oof_metrics": oof}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
