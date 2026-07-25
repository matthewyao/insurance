from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import RISK_TAG_DATA_PATH
from .db import connect


SOURCE_TYPES = ("官方提供", "自行补充")


def load_risk_tag_source(path: Path = RISK_TAG_DATA_PATH) -> dict:
    """读取由附件“风险标签”工作表生成的标签目录。"""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(f"风险标签数据源格式无效：{path}")
    tags = payload.get("risk_tags")
    if not isinstance(tags, list):
        raise ValueError(f"风险标签数据源格式无效：{path}")

    for index, item in enumerate(tags, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"风险标签第 {index} 条不是对象")
        if not str(item.get("risk_tag") or "").strip():
            raise ValueError(f"风险标签第 {index} 条缺少 risk_tag")
        if item.get("source_type") not in SOURCE_TYPES:
            raise ValueError(
                f"风险标签第 {index} 条 source_type 必须为：{' / '.join(SOURCE_TYPES)}"
            )
    return payload


def build_risk_tag_catalog(
    payload: dict,
    related_case_counts: dict[str, int] | None = None,
    case_count: int = 0,
) -> dict:
    """把标签定义与当前案例库中的关联数量合并为页面数据。"""
    related_case_counts = related_case_counts or {}
    tags = []
    source_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()

    for raw in payload["risk_tags"]:
        source_type = str(raw["source_type"])
        category = str(raw.get("category") or "未分类").strip() or "未分类"
        risk_tag = str(raw["risk_tag"]).strip()
        related_case_count = max(0, int(related_case_counts.get(risk_tag, 0)))

        source_counts[source_type] += 1
        category_counts[category] += 1
        tags.append(
            {
                "source_row": int(raw.get("source_row") or 0),
                "category": category,
                "risk_tag": risk_tag,
                "description": str(raw.get("description") or "").strip(),
                "source_type": source_type,
                "is_supplemental": source_type == "自行补充",
                "related_case_count": related_case_count,
                "coverage_pct": (
                    round(related_case_count / case_count * 100, 1)
                    if case_count
                    else 0.0
                ),
            }
        )

    return {
        "source_file": payload.get("source_file", ""),
        "source_sheet": payload.get("source_sheet", ""),
        "total": len(tags),
        "official_count": source_counts["官方提供"],
        "supplemental_count": source_counts["自行补充"],
        "category_count": len(category_counts),
        "case_count": case_count,
        "categories": [
            {"name": name, "count": count}
            for name, count in category_counts.most_common()
        ],
        "tags": tags,
    }


def risk_tag_catalog(path: Path = RISK_TAG_DATA_PATH) -> dict:
    payload = load_risk_tag_source(path)
    with connect() as conn:
        case_count = int(
            conn.execute("SELECT COUNT(*) AS n FROM cases").fetchone()["n"]
        )
        rows = conn.execute(
            """
            SELECT target_id, COUNT(DISTINCT source_id) AS n
            FROM graph_edges
            WHERE target_type = 'risk_tag'
              AND target_id IS NOT NULL
              AND TRIM(target_id) != ''
            GROUP BY target_id
            """
        ).fetchall()
    counts = {str(row["target_id"]): int(row["n"]) for row in rows}
    return build_risk_tag_catalog(payload, counts, case_count)
