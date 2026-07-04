#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("COMPETITION_TRAINED_RERANKER", "0")

import numpy as np

from app.competition import DEFAULT_COMPETITION_DIR, RERANKER_FEATURE_NAMES
from scripts.train_fact_reranker import build_training_rows, metrics, train_model
from scripts.train_pairwise_reranker import train_pairwise_model


def pointwise_scores(model, rows: list[dict]) -> list[float]:
    X = np.asarray([row["features"] for row in rows], dtype=float)
    return [float(value) for value in model.predict_proba(X)[:, 1]]


def pairwise_scores(model: dict, rows: list[dict]) -> list[float]:
    weights = model["coef"]
    return [float(sum(float(value) * weight for value, weight in zip(row["features"], weights))) for row in rows]


def minmax_by_query(rows: list[dict], values: list[float]) -> list[float]:
    grouped: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(row["query_id"], []).append(index)
    output = [0.0 for _ in values]
    for indices in grouped.values():
        subset = [values[index] for index in indices]
        lo = min(subset)
        hi = max(subset)
        width = max(hi - lo, 1e-9)
        for index in indices:
            output[index] = (values[index] - lo) / width
    return output


def evaluate_oof(
    rows: list[dict],
    negatives_per_positive: int,
    seed: int,
    blend_values: list[float],
    risk_weights: dict[str, float] | None = None,
) -> tuple[dict, dict]:
    predicted = []
    for fold in sorted({row["fold"] for row in rows}):
        train_rows = [row for row in rows if row["fold"] != fold]
        test_rows = [row for row in rows if row["fold"] == fold]
        pointwise = train_model(train_rows, risk_weights=risk_weights)
        pairwise = train_pairwise_model(train_rows, negatives_per_positive, seed + fold, risk_weights=risk_weights)
        point_scores = minmax_by_query(test_rows, pointwise_scores(pointwise, test_rows))
        pair_scores = minmax_by_query(test_rows, pairwise_scores(pairwise, test_rows))
        for row, point_score, pair_score in zip(test_rows, point_scores, pair_scores):
            item = dict(row)
            item["pointwise_score"] = point_score
            item["pairwise_score"] = pair_score
            predicted.append(item)

    metrics_by_blend = {}
    for blend in blend_values:
        scored = []
        for row in predicted:
            item = dict(row)
            item["model_score"] = (1.0 - blend) * row["pointwise_score"] + blend * row["pairwise_score"]
            scored.append(item)
        metrics_by_blend[f"{blend:.2f}"] = metrics(scored, "model_score")
    base_metrics = metrics(predicted, "base_rank_score")
    return base_metrics, metrics_by_blend


def full_model_weights(
    rows: list[dict],
    negatives_per_positive: int,
    seed: int,
    pairwise_blend: float,
    risk_weights: dict[str, float] | None = None,
) -> dict:
    pointwise = train_model(rows, risk_weights=risk_weights)
    scaler = pointwise.named_steps["standardscaler"]
    classifier = pointwise.named_steps["logisticregression"]
    point_weights = classifier.coef_[0] / np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    point_intercept = float(classifier.intercept_[0] - np.sum(classifier.coef_[0] * scaler.mean_ / np.where(scaler.scale_ == 0, 1.0, scaler.scale_)))
    pairwise = train_pairwise_model(rows, negatives_per_positive, seed, risk_weights=risk_weights)
    pair_weights = np.asarray(pairwise["coef"], dtype=float)
    combined = (1.0 - pairwise_blend) * point_weights + pairwise_blend * pair_weights
    intercept = (1.0 - pairwise_blend) * point_intercept
    return {
        "coef": [float(value) for value in combined],
        "intercept": float(intercept),
        "pointwise_intercept": point_intercept,
        "pairwise_rows": pairwise["pairwise_rows"],
        "positive_pair_rows": pairwise["positive_pair_rows"],
    }


def choose_best(metrics_by_blend: dict) -> tuple[float, dict]:
    def key(item: tuple[str, dict]) -> tuple[float, float, float, float]:
        _, value = item
        return (value["recall_at_5"], value["recall_at_10"], value["mrr"], value["recall_at_3"])

    blend, value = max(metrics_by_blend.items(), key=key)
    return float(blend), value


def export_model(
    rows: list[dict],
    output_path: str | Path,
    version: str,
    top_k: int,
    negatives_per_positive: int,
    seed: int,
    best_blend: float,
    oof: dict,
    risk_weights: dict[str, float] | None = None,
) -> dict:
    model = full_model_weights(rows, negatives_per_positive, seed, best_blend, risk_weights=risk_weights)
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": version,
        "candidate_top_k": top_k,
        "model_type": "pointwise_pairwise_linear_ensemble",
        "pairwise_blend": best_blend,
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
    parser = argparse.ArgumentParser(description="训练 pointwise + pairwise 融合 reranker")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--dataset", default="train_kfold", help="训练 query 口径，如 train_kfold / train180_kfold")
    parser.add_argument("--negatives-per-positive", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--blends", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--output", default="outputs/reranker/fact_reranker_v21_ensemble_top100.json")
    parser.add_argument("--version", default="v21_ensemble_reranker_top100")
    parser.add_argument("--risk-weights", default="", help="JSON 风险类型训练权重")
    args = parser.parse_args()

    rows = build_training_rows(args.data_dir, args.top_k, dataset=args.dataset)
    blend_values = [float(part) for part in args.blends.split(",") if part.strip()]
    risk_weights = json.loads(args.risk_weights) if args.risk_weights else None
    base, blend_metrics = evaluate_oof(rows, args.negatives_per_positive, args.seed, blend_values, risk_weights=risk_weights)
    best_blend, best_metrics = choose_best(blend_metrics)
    oof = {"base": base, "blend_metrics": blend_metrics, "best_blend": best_blend, "model": best_metrics}
    result = export_model(rows, args.output, args.version, args.top_k, args.negatives_per_positive, args.seed, best_blend, oof, risk_weights=risk_weights)
    print(json.dumps({"path": result["path"], "best_blend": best_blend, "oof_metrics": oof}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
