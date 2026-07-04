#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("COMPETITION_TRAINED_RERANKER", "0")

import numpy as np

from app.competition import DEFAULT_COMPETITION_DIR, data_paths, evaluation_queries, normalize_space, parse_expected_risks
from scripts.train_ensemble_reranker import minmax_by_query, pairwise_scores, pointwise_scores
from scripts.train_fact_reranker import build_training_rows, train_model
from scripts.train_pairwise_reranker import train_pairwise_model


def rank_metrics(ranks: list[int | None], total: int) -> dict:
    hits = {1: 0, 3: 0, 5: 0, 10: 0, 20: 0, 50: 0, 100: 0}
    reciprocal = 0.0
    buckets = Counter()
    for rank in ranks:
        if not rank:
            buckets["miss"] += 1
            continue
        for k in hits:
            if rank <= k:
                hits[k] += 1
        reciprocal += 1.0 / rank
        if rank <= 10:
            buckets["01-10"] += 1
        elif rank <= 20:
            buckets["11-20"] += 1
        elif rank <= 50:
            buckets["21-50"] += 1
        elif rank <= 100:
            buckets["51-100"] += 1
        else:
            buckets[">100"] += 1
    output = {f"recall_at_{k}": round(hits[k] / total, 4) if total else 0 for k in hits}
    output["mrr"] = round(reciprocal / total, 4) if total else 0
    output["rank_buckets"] = dict(buckets)
    return output


def first_rank(sorted_rows: list[dict], gold_cases: set[str]) -> int | None:
    for index, row in enumerate(sorted_rows, start=1):
        if row["case_id"] in gold_cases:
            return index
    return None


def score_oof(rows: list[dict], negatives_per_positive: int, seed: int, blend: float) -> list[dict]:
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
            item["model_score"] = (1.0 - blend) * point_score + blend * pair_score
            predicted.append(item)
    return predicted


def diagnose(data_dir: str | Path, top_k: int, negatives_per_positive: int, seed: int, blend: float) -> dict:
    paths = data_paths(data_dir)
    _, queries = evaluation_queries(paths["root"], "train_kfold")
    query_meta = {
        normalize_space(query.get("query_id", "")): {
            "gold_cases": {item["case_id"] for item in query.get("relevant_cases", []) or []},
            "risks": sorted(parse_expected_risks(query.get("expected_risk_type", ""))) or ["其他"],
        }
        for query in queries
    }
    rows = build_training_rows(paths["root"], top_k)
    scored = score_oof(rows, negatives_per_positive, seed, blend)
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in scored:
        by_query[row["query_id"]].append(row)

    overall_base_ranks = []
    overall_model_ranks = []
    by_risk: dict[str, dict] = defaultdict(lambda: {"total": 0, "base_ranks": [], "model_ranks": []})
    for query_id, candidates in by_query.items():
        meta = query_meta.get(normalize_space(query_id), {"gold_cases": set(), "risks": ["其他"]})
        gold_cases = meta["gold_cases"]
        base_rank = first_rank(sorted(candidates, key=lambda row: row["base_rank"]), gold_cases)
        model_rank = first_rank(sorted(candidates, key=lambda row: row["model_score"], reverse=True), gold_cases)
        overall_base_ranks.append(base_rank)
        overall_model_ranks.append(model_rank)
        for risk in meta["risks"]:
            by_risk[risk]["total"] += 1
            by_risk[risk]["base_ranks"].append(base_rank)
            by_risk[risk]["model_ranks"].append(model_rank)

    risk_rows = []
    for risk, values in by_risk.items():
        total = values["total"]
        if total < 3:
            continue
        base = rank_metrics(values["base_ranks"], total)
        model = rank_metrics(values["model_ranks"], total)
        risk_rows.append(
            {
                "risk": risk,
                "total": total,
                "base_recall_at_10": base["recall_at_10"],
                "base_recall_at_100": base["recall_at_100"],
                "model_recall_at_5": model["recall_at_5"],
                "model_recall_at_10": model["recall_at_10"],
                "model_recall_at_100": model["recall_at_100"],
                "model_mrr": model["mrr"],
                "rank_buckets": model["rank_buckets"],
                "delta_recall_at_10": round(model["recall_at_10"] - base["recall_at_10"], 4),
            }
        )
    return {
        "dataset": "train_kfold",
        "top_k": top_k,
        "blend": blend,
        "negatives_per_positive": negatives_per_positive,
        "total": len(by_query),
        "overall": {
            "base": rank_metrics(overall_base_ranks, len(by_query)),
            "model": rank_metrics(overall_model_ranks, len(by_query)),
        },
        "worst_by_model_recall_at_10": sorted(risk_rows, key=lambda item: (item["model_recall_at_10"], item["model_recall_at_5"], -item["total"]))[:12],
        "worst_by_coverage_at_100": sorted(risk_rows, key=lambda item: (item["model_recall_at_100"], item["model_recall_at_10"], -item["total"]))[:12],
        "best_lift_at_10": sorted(risk_rows, key=lambda item: item["delta_recall_at_10"], reverse=True)[:12],
        "risks": sorted(risk_rows, key=lambda item: item["risk"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="按风险类型诊断训练集 OOF 召回")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--negatives-per-positive", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--blend", type=float, default=0.4)
    parser.add_argument("--output", default="outputs/diagnostics/train_oof_by_risk_latest.json")
    args = parser.parse_args()
    result = diagnose(args.data_dir, args.top_k, args.negatives_per_positive, args.seed, args.blend)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["dataset", "top_k", "overall", "worst_by_model_recall_at_10", "worst_by_coverage_at_100"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
