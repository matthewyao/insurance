#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "测试集" / "配套数据"
DEFAULT_BASELINE = (
    ROOT_DIR
    / "outputs"
    / "baselines"
    / "baseline_2026-06-29_v46_train180_low_risk_prior_training_keyword_neighbor_cap38_valid120.json"
)
DEFAULT_INSTRUCT = (
    "Given an insurance compliance review query, retrieve relevant regulatory enforcement cases "
    "and evidence passages."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在固定 train180 / valid120 边界下评估远程 Embedding 方案")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--annotations", default="", help="新版 300 条 JSONL；为空时使用 data-dir 下默认文件")
    parser.add_argument("--credential-csv", default="", help="阿里云导出的业务空间 API Key CSV")
    parser.add_argument("--provider", choices=["dashscope", "openai", "ollama"], default="dashscope")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="", help="优先使用环境变量/credential-csv，避免在命令行明文传入")
    parser.add_argument("--model", default="qwen3.7-text-embedding")
    parser.add_argument("--dimensions", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=900)
    parser.add_argument("--query-instruct", default=DEFAULT_INSTRUCT)
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def read_credential_csv(path: str | Path) -> dict[str, str]:
    if not path:
        return {}
    with Path(path).expanduser().open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    return {row[0].strip(): row[1].strip() for row in rows if len(row) >= 2 and row[0].strip()}


def configure_environment(args: argparse.Namespace, credentials: dict[str, str]) -> None:
    base_url = args.base_url
    if not base_url and args.provider == "dashscope":
        base_url = credentials.get("dashScope", "")
    if not base_url and args.provider == "openai":
        base_url = credentials.get("openAiCompatible", "")
    api_key = args.api_key or os.getenv("COMPETITION_REMOTE_EMBEDDING_API_KEY", "") or credentials.get("apiKey", "")
    if args.provider != "ollama" and (not base_url or not api_key):
        raise SystemExit("缺少远程 Embedding 的 base URL 或 API Key")
    settings = {
        "COMPETITION_REMOTE_EMBEDDING": "1",
        "COMPETITION_REMOTE_EMBEDDING_PROVIDER": args.provider,
        "COMPETITION_REMOTE_EMBEDDING_URL": base_url,
        "COMPETITION_REMOTE_EMBEDDING_MODEL": args.model,
        "COMPETITION_REMOTE_EMBEDDING_API_KEY": api_key,
        "COMPETITION_REMOTE_EMBEDDING_DIMENSIONS": str(args.dimensions),
        "COMPETITION_REMOTE_EMBEDDING_QUERY_INSTRUCT": args.query_instruct,
        "COMPETITION_REMOTE_EMBEDDING_STRICT": "1",
        "COMPETITION_REMOTE_EMBEDDING_RETRIES": "3",
        "COMPETITION_REMOTE_EMBEDDING_TIMEOUT": "90",
        "COMPETITION_REMOTE_EMBEDDING_BATCH_SIZE": str(args.batch_size),
        "COMPETITION_REMOTE_EMBEDDING_MAX_CHARS": str(args.max_chars),
        "COMPETITION_SUPERVISION_DATASET": "train180",
        "COMPETITION_TRAIN_VALIDATION_SPLIT_COUNT": "180",
        "COMPETITION_USE_VALIDATION_LABELS": "0",
        "COMPETITION_TRAINED_RERANKER": "0",
        "COMPETITION_TRAIN_PROFILE_INDEX": "0",
        "COMPETITION_LABELED_QUERY_MEMORY": "0",
        "COMPETITION_LABELED_CASE_NEIGHBOR": "1",
        "COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N": "10",
        "COMPETITION_LABELED_RISK_PRIOR": "1",
        "COMPETITION_SCORE_PRIOR_MAX": "0.15",
        "COMPETITION_SCORE_NEIGHBOR_MAX": "3.8",
        "COMPETITION_CASE_PROFILE_NEIGHBOR": "1",
    }
    if args.annotations:
        settings["COMPETITION_TRAIN_QUERIES_PATH"] = str(Path(args.annotations).expanduser().resolve())
    os.environ.update(settings)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"标注文件第 {line_number} 行不是有效 JSON：{exc}") from exc
    return rows


def validate_annotations(path: Path, case_ids: set[str]) -> dict[str, Any]:
    rows = read_jsonl(path)
    if len(rows) != 300:
        raise SystemExit(f"标注文件必须正好 300 条，实际为 {len(rows)} 条：{path}")
    query_ids = [str(row.get("query_id", "")).strip() for row in rows]
    if len(set(query_ids)) != len(query_ids) or any(not query_id for query_id in query_ids):
        raise SystemExit("标注文件存在空 query_id 或重复 query_id")
    expected_ids = [f"T{index:03d}" for index in range(1, 301)]
    if query_ids != expected_ids:
        raise SystemExit("标注文件必须按 T001-T300 顺序排列，才能使用固定前180/后120切分")
    missing_fields: list[str] = []
    unknown_cases: set[str] = set()
    empty_relevance: list[str] = []
    for row in rows:
        query_id = str(row.get("query_id", "")).strip()
        if not str(row.get("query_text", "")).strip() or not str(row.get("expected_risk_type", "")).strip():
            missing_fields.append(query_id)
        relevant = row.get("relevant_cases") or []
        if not relevant:
            empty_relevance.append(query_id)
        for item in relevant:
            case_id = str(item.get("case_id", "")).strip()
            if case_id and case_id not in case_ids:
                unknown_cases.add(case_id)
    if missing_fields:
        raise SystemExit(f"以下标注缺少 query_text 或 expected_risk_type：{missing_fields[:10]}")
    if empty_relevance:
        raise SystemExit(f"以下标注没有 relevant_cases：{empty_relevance[:10]}")
    if unknown_cases:
        raise SystemExit(f"标注引用了不存在的案例 ID：{sorted(unknown_cases)[:20]}")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "total": len(rows),
        "train_count": 180,
        "validation_count": 120,
        "train_ids": [query_ids[0], query_ids[179]],
        "validation_ids": [query_ids[180], query_ids[-1]],
    }


def extract_baseline_metrics(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("valid120", {}).get("metrics") or data.get("metrics") or {}
    return {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))}


def metric_delta(current: dict[str, Any], baseline: dict[str, float]) -> dict[str, float]:
    return {
        key: round(float(current[key]) - float(baseline[key]), 4)
        for key in current.keys() & baseline.keys()
        if isinstance(current[key], (int, float))
    }


def main() -> None:
    args = parse_args()
    credentials = read_credential_csv(args.credential_csv)
    configure_environment(args, credentials)
    sys.path.insert(0, str(ROOT_DIR))

    from app.competition import (  # noqa: PLC0415
        data_paths,
        embedding_cache_path,
        evaluate_training_set,
        get_competition_index,
        load_competition_cases,
        resolved_remote_embedding_provider,
    )

    paths = data_paths(args.data_dir)
    cases = load_competition_cases(args.data_dir)
    annotations = validate_annotations(paths["train"], {str(case.get("case_id", "")) for case in cases})
    baseline_path = Path(args.baseline).expanduser().resolve()
    baseline_metrics = extract_baseline_metrics(baseline_path)

    started = time.monotonic()
    started_at = datetime.now(timezone.utc).astimezone().isoformat()
    print(
        json.dumps(
            {
                "status": "running",
                "provider": resolved_remote_embedding_provider(),
                "model": args.model,
                "annotations_sha256": annotations["sha256"],
                "split": "T001-T180 / T181-T300",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    result = evaluate_training_set(data_dir=args.data_dir, dataset="valid120", top_k=5, write_latest=False)
    index = get_competition_index(args.data_dir)
    elapsed = round(time.monotonic() - started, 3)
    output = {
        "experiment": {
            "started_at": started_at,
            "duration_seconds": elapsed,
            "provider": resolved_remote_embedding_provider(),
            "provider_label": index.get("embedding_provider"),
            "model": args.model,
            "dimensions": args.dimensions,
            "query_instruct": args.query_instruct,
            "max_chars": args.max_chars,
            "batch_size": args.batch_size,
            "embedding_shape": list(index["embedding_matrix"].shape) if index.get("embedding_matrix") is not None else None,
            "cache_path": str(embedding_cache_path()),
            "supervision_dataset": "train180",
            "validation_dataset": "valid120",
            "validation_labels_used_for_supervision": False,
            "trained_reranker": False,
        },
        "annotations": annotations,
        "baseline": {
            "path": str(baseline_path),
            "metrics": baseline_metrics,
        },
        "comparison": {
            "delta_vs_baseline": metric_delta(result["metrics"], baseline_metrics),
        },
        "result": result,
    }
    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(output_path),
                "duration_seconds": elapsed,
                "provider_label": index.get("embedding_provider"),
                "embedding_shape": output["experiment"]["embedding_shape"],
                "metrics": result["metrics"],
                "delta_vs_baseline": output["comparison"]["delta_vs_baseline"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
