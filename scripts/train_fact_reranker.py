#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.competition import (
    DEFAULT_COMPETITION_DIR,
    DEFAULT_RERANKER_PATH,
    RERANKER_FEATURE_NAMES,
    TRAIN_EVAL_FOLDS,
    competition_search,
    data_paths,
    evaluation_queries,
    parse_expected_risks,
    query_fold_exclusions,
    reranker_features,
    split_validation_query_ids,
)


def metrics(rows: list[dict], score_key: str) -> dict:
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_query[row["query_id"]].append(row)
    total = len(by_query)
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    reciprocal = 0.0
    for candidates in by_query.values():
        ranked = sorted(candidates, key=lambda item: item[score_key], reverse=True)
        hit_rank = None
        for idx, item in enumerate(ranked, start=1):
            if item["label"]:
                hit_rank = idx
                break
        for k in hits:
            if hit_rank and hit_rank <= k:
                hits[k] += 1
        if hit_rank:
            reciprocal += 1.0 / hit_rank
    return {
        "total": total,
        "recall_at_1": round(hits[1] / total, 4) if total else 0,
        "recall_at_3": round(hits[3] / total, 4) if total else 0,
        "recall_at_5": round(hits[5] / total, 4) if total else 0,
        "recall_at_10": round(hits[10] / total, 4) if total else 0,
        "mrr": round(reciprocal / total, 4) if total else 0,
    }


def build_training_rows(data_dir: str | Path, top_k: int, dataset: str = "train_kfold") -> list[dict]:
    paths = data_paths(data_dir)
    dataset_name, queries = evaluation_queries(paths["root"], dataset)
    fold_exclusions = query_fold_exclusions(queries) if dataset_name in {"train_kfold", "train180_kfold"} else {}
    split_validation_exclusions = split_validation_query_ids(paths["root"]) if dataset_name in {"train180", "train180_kfold"} else set()
    query_fold = {
        query_id: int(hashlib.sha256(query_id.encode("utf-8")).hexdigest()[:8], 16) % max(2, TRAIN_EVAL_FOLDS)
        for query_id in (fold_exclusions or {normalize_query_id(query) for query in queries})
    }
    rows = []
    for idx, query in enumerate(queries, start=1):
        query_id = query.get("query_id", "")
        query_risks = sorted(parse_expected_risks(query.get("expected_risk_type", "")))
        gold_cases = {item["case_id"] for item in query.get("relevant_cases", []) or []}
        result = competition_search(
            query["query_text"],
            top_k=top_k,
            data_dir=paths["root"],
            prior_scope="train",
            exclude_supervision_query_ids=set(split_validation_exclusions) | fold_exclusions.get(query_id, set()),
        )
        base_scores = [float(match.get("score", 0.0) or 0.0) for match in result["matches"]]
        min_score = min(base_scores) if base_scores else 0.0
        max_score = max(base_scores) if base_scores else 1.0
        for rank, match in enumerate(result["matches"], start=1):
            features = reranker_features(match, rank, min_score, max_score)
            rows.append(
                {
                    "query_id": query_id,
                    "fold": query_fold.get(query_id, 0),
                    "case_id": match["external_id"],
                    "query_risks": query_risks,
                    "query_predicted_risks": match.get("query_risk_names", []),
                    "label": 1 if match["external_id"] in gold_cases else 0,
                    "base_rank": rank,
                    "base_rank_score": -rank,
                    "features": features,
                }
            )
        if idx % 50 == 0:
            print(f"built {idx} queries", flush=True)
    return rows


def normalize_query_id(query: dict) -> str:
    return str(query.get("query_id") or query.get("question_id") or "").strip()


def row_training_weight(row: dict, risk_weights: dict[str, float] | None = None) -> float:
    if not risk_weights:
        return 1.0
    weights = [float(risk_weights.get(risk, 1.0)) for risk in row.get("query_risks", []) or []]
    return max([1.0, *weights])


def train_model(rows: list[dict], risk_weights: dict[str, float] | None = None):
    X = np.asarray([row["features"] for row in rows], dtype=float)
    y = np.asarray([row["label"] for row in rows], dtype=int)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", C=0.1, solver="liblinear"),
    )
    sample_weight = np.asarray([row_training_weight(row, risk_weights) for row in rows], dtype=float) if risk_weights else None
    if sample_weight is None:
        model.fit(X, y)
    else:
        model.fit(X, y, logisticregression__sample_weight=sample_weight)
    return model


def evaluate_oof(rows: list[dict]) -> dict:
    predicted = []
    for fold in sorted({row["fold"] for row in rows}):
        train_rows = [row for row in rows if row["fold"] != fold]
        test_rows = [row for row in rows if row["fold"] == fold]
        model = train_model(train_rows)
        probabilities = model.predict_proba(np.asarray([row["features"] for row in test_rows], dtype=float))[:, 1]
        for row, probability in zip(test_rows, probabilities):
            item = dict(row)
            item["model_score"] = float(probability)
            predicted.append(item)
    return {
        "base": metrics(predicted, "base_rank_score"),
        "model": metrics(predicted, "model_score"),
    }


def export_model(model, output_path: str | Path, oof_metrics: dict, rows: list[dict], version: str, candidate_top_k: int) -> dict:
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    output = Path(output_path)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "version": version,
        "candidate_top_k": candidate_top_k,
        "feature_names": RERANKER_FEATURE_NAMES,
        "mean": [float(value) for value in scaler.mean_],
        "scale": [float(value) if float(value) != 0 else 1.0 for value in scaler.scale_],
        "coef": [float(value) for value in classifier.coef_[0]],
        "intercept": float(classifier.intercept_[0]),
        "training_rows": len(rows),
        "positive_rows": int(sum(row["label"] for row in rows)),
        "oof_metrics": oof_metrics,
    }
    output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(output), "artifact": artifact}


def main() -> None:
    parser = argparse.ArgumentParser(description="训练轻量事实级二阶段 reranker")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--top-k", type=int, default=20, help="每个 query 的训练候选数")
    parser.add_argument("--dataset", default="train_kfold", help="训练 query 口径，如 train_kfold / train180_kfold")
    parser.add_argument("--output", default=str(DEFAULT_RERANKER_PATH), help="输出 reranker JSON")
    parser.add_argument("--version", default="fact_reranker_logistic", help="写入 artifact 的版本名")
    args = parser.parse_args()
    rows = build_training_rows(args.data_dir, args.top_k, dataset=args.dataset)
    oof = evaluate_oof(rows)
    model = train_model(rows)
    result = export_model(model, args.output, oof, rows, args.version, args.top_k)
    print(json.dumps({"path": result["path"], "oof_metrics": oof}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
