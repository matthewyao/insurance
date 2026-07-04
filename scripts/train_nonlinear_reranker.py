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

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier

from app.competition import DEFAULT_COMPETITION_DIR, RERANKER_FEATURE_NAMES
from scripts.train_fact_reranker import build_training_rows, metrics


def train_model(rows: list[dict], model_type: str, seed: int):
    X = np.asarray([row["features"] for row in rows], dtype=float)
    y = np.asarray([row["label"] for row in rows], dtype=int)
    if model_type == "hist_gbdt":
        model = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=0.2,
            class_weight="balanced",
            random_state=seed,
        )
    elif model_type == "gbdt":
        model = GradientBoostingClassifier(
            n_estimators=80,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=20,
            subsample=0.85,
            random_state=seed,
        )
    elif model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_type == "extra_trees":
        model = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"unknown model_type: {model_type}")
    model.fit(X, y)
    return model


def predict_scores(model, rows: list[dict]) -> list[float]:
    X = np.asarray([row["features"] for row in rows], dtype=float)
    if hasattr(model, "predict_proba"):
        return [float(value) for value in model.predict_proba(X)[:, 1]]
    scores = model.decision_function(X)
    return [float(value) for value in scores]


def evaluate_oof(rows: list[dict], model_type: str, seed: int) -> dict:
    predicted = []
    for fold in sorted({row["fold"] for row in rows}):
        train_rows = [row for row in rows if row["fold"] != fold]
        test_rows = [row for row in rows if row["fold"] == fold]
        model = train_model(train_rows, model_type, seed + fold)
        scores = predict_scores(model, test_rows)
        for row, score in zip(test_rows, scores):
            item = dict(row)
            item["model_score"] = score
            predicted.append(item)
    return {
        "base": metrics(predicted, "base_rank_score"),
        "model": metrics(predicted, "model_score"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练轻量非线性 reranker")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--model-types", default="hist_gbdt,gbdt,rf,extra_trees")
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--output-dir", default="outputs/reranker")
    parser.add_argument("--version", default="v31_nonlinear_top100")
    args = parser.parse_args()

    rows = build_training_rows(args.data_dir, args.top_k)
    model_types = [part.strip() for part in args.model_types.split(",") if part.strip()]
    results = {}
    for model_type in model_types:
        results[model_type] = evaluate_oof(rows, model_type, args.seed)
    best_type, best_result = max(
        results.items(),
        key=lambda item: (
            item[1]["model"]["recall_at_5"],
            item[1]["model"]["recall_at_10"],
            item[1]["model"]["mrr"],
        ),
    )
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    model = train_model(rows, best_type, args.seed)
    model_path = output_dir / f"{args.version}_{best_type}.joblib"
    joblib.dump(model, model_path)
    artifact = {
        "version": args.version,
        "candidate_top_k": args.top_k,
        "model_type": "sklearn_nonlinear",
        "sklearn_model_type": best_type,
        "model_path": str(model_path.relative_to(ROOT_DIR)),
        "feature_names": RERANKER_FEATURE_NAMES,
        "training_rows": len(rows),
        "positive_rows": int(sum(row["label"] for row in rows)),
        "oof_metrics": best_result,
        "all_oof_metrics": results,
    }
    artifact_path = output_dir / f"{args.version}_{best_type}.json"
    artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"artifact_path": str(artifact_path), "model_path": str(model_path), "best_type": best_type, "oof_metrics": best_result, "all_oof_metrics": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
