#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.competition import DEFAULT_COMPETITION_DIR, competition_search, first_hit_rank, sealed_test_queries


def diagnose(data_dir: str | Path, top_k: int) -> dict:
    queries = sealed_test_queries(data_dir)
    ks = [1, 3, 5, 10, 20, 50, 100]
    ks = [k for k in ks if k <= top_k]
    if top_k not in ks:
        ks.append(top_k)
    hits = {k: 0 for k in ks}
    reciprocal = 0.0
    buckets = {"miss": 0, "01-10": 0, "11-20": 0, "21-50": 0, "51-100": 0, ">100": 0}
    for query in queries:
        result = competition_search(query["query_text"], top_k=top_k, data_dir=data_dir, prior_scope="train")
        predicted_ids = [match["external_id"] for match in result["matches"]]
        gold_ids = [item["case_id"] for item in query.get("relevant_cases", [])]
        rank = first_hit_rank(predicted_ids, gold_ids)
        if rank:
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
        else:
            buckets["miss"] += 1
        for k in ks:
            if rank and rank <= k:
                hits[k] += 1
    total = len(queries)
    return {
        "data_dir": str(data_dir),
        "dataset": "sealed_test",
        "top_k": top_k,
        "total": total,
        "metrics": {f"recall_at_{k}": round(hits[k] / total, 4) if total else 0.0 for k in ks}
        | {"mrr": round(reciprocal / total, 4) if total else 0.0},
        "rank_buckets": buckets,
        "label_usage": "仅输出聚合排名桶；不输出逐题答案、case_id、query_text 或错误明细。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="封存测试集 TopK 聚合排名桶诊断")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--output", default="outputs/diagnostics/sealed_rank_buckets_latest.json")
    args = parser.parse_args()
    result = diagnose(Path(args.data_dir), args.top_k)
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
