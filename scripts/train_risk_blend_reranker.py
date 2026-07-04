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

from app.competition import DEFAULT_COMPETITION_DIR, RERANKER_FEATURE_NAMES
from scripts.train_ensemble_reranker import minmax_by_query, pairwise_scores, pointwise_scores
from scripts.train_fact_reranker import build_training_rows, metrics, train_model
from scripts.train_pairwise_reranker import train_pairwise_model


DEFAULT_RISK_BLENDS = {
    "销售误导": 0.0,
    "欺骗投保人": 0.1,
    "虚假宣传": 0.2,
    "培训材料违规": 0.0,
    "产品说明会违规": 0.2,
    "诱导投保": 0.5,
    "贬低竞品": 0.7,
    "不当比较": 0.5,
    "赠送利益": 0.5,
    "回扣返佣": 0.8,
    "合同外利益": 0.3,
}


def choose_blend(row: dict, risk_blends: dict[str, float], default_blend: float) -> float:
    risks = row.get("query_predicted_risks") or row.get("query_risks") or []
    values = [float(risk_blends[risk]) for risk in risks if risk in risk_blends]
    if not values:
        return default_blend
    return max(values)


def evaluate_oof(rows: list[dict], negatives_per_positive: int, seed: int, risk_blends: dict[str, float], default_blend: float) -> dict:
    predicted = []
    for fold in sorted({row["fold"] for row in rows}):
        train_rows = [row for row in rows if row["fold"] != fold]
        test_rows = [row for row in rows if row["fold"] == fold]
        pointwise = train_model(train_rows)
        pairwise = train_pairwise_model(train_rows, negatives_per_positive, seed + fold)
        point_scores = minmax_by_query(test_rows, pointwise_scores(pointwise, test_rows))
        pair_scores = minmax_by_query(test_rows, pairwise_scores(pairwise, test_rows))
        for row, point_score, pair_score in zip(test_rows, point_scores, pair_scores):
            item = dict(row)
            blend = choose_blend(row, risk_blends, default_blend)
            item["model_score"] = (1.0 - blend) * point_score + blend * pair_score
            item["risk_blend"] = blend
            predicted.append(item)
    return {
        "base": metrics(predicted, "base_rank_score"),
        "model": metrics(predicted, "model_score"),
    }


def pointwise_linear_weights(model) -> dict:
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    weights = classifier.coef_[0] / scale
    intercept = float(classifier.intercept_[0] - np.sum(classifier.coef_[0] * scaler.mean_ / scale))
    return {"coef": [float(value) for value in weights], "intercept": intercept}


def export_model(
    rows: list[dict],
    output_path: str | Path,
    version: str,
    top_k: int,
    negatives_per_positive: int,
    seed: int,
    risk_blends: dict[str, float],
    default_blend: float,
    oof: dict,
) -> dict:
    pointwise = pointwise_linear_weights(train_model(rows))
    pairwise = train_pairwise_model(rows, negatives_per_positive, seed)
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": version,
        "candidate_top_k": top_k,
        "model_type": "risk_blend_pointwise_pairwise",
        "feature_names": RERANKER_FEATURE_NAMES,
        "mean": [0.0 for _ in RERANKER_FEATURE_NAMES],
        "scale": [1.0 for _ in RERANKER_FEATURE_NAMES],
        "coef": pointwise["coef"],
        "intercept": pointwise["intercept"],
        "pointwise_coef": pointwise["coef"],
        "pointwise_intercept": pointwise["intercept"],
        "pairwise_coef": pairwise["coef"],
        "pairwise_intercept": pairwise["intercept"],
        "default_blend": default_blend,
        "risk_blends": risk_blends,
        "training_rows": len(rows),
        "positive_rows": int(sum(row["label"] for row in rows)),
        "pairwise_rows": pairwise["pairwise_rows"],
        "positive_pair_rows": pairwise["positive_pair_rows"],
        "negatives_per_positive": negatives_per_positive,
        "oof_metrics": oof,
    }
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(output), "artifact": artifact}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练按风险类型自适应 blend 的 reranker")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--dataset", default="train_kfold", help="训练 query 口径，如 train_kfold / train180_kfold")
    parser.add_argument("--negatives-per-positive", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--default-blend", type=float, default=0.3)
    parser.add_argument("--risk-blends", default="", help="JSON 风险类型 blend 映射")
    parser.add_argument("--output", default="outputs/reranker/fact_reranker_v27_risk_blend_top100.json")
    parser.add_argument("--version", default="v27_risk_blend_top100")
    args = parser.parse_args()

    risk_blends = dict(DEFAULT_RISK_BLENDS)
    if args.risk_blends:
        risk_blends.update({key: float(value) for key, value in json.loads(args.risk_blends).items()})
    rows = build_training_rows(args.data_dir, args.top_k, dataset=args.dataset)
    oof = evaluate_oof(rows, args.negatives_per_positive, args.seed, risk_blends, args.default_blend)
    result = export_model(rows, args.output, args.version, args.top_k, args.negatives_per_positive, args.seed, risk_blends, args.default_blend, oof)
    print(json.dumps({"path": result["path"], "risk_blends": risk_blends, "oof_metrics": oof}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
