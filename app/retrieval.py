from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .db import connect
from .text import infer_risk_tags, normalize_space, split_tags


def _safe_fts_query(query: str) -> str:
    tokens = [t for t in normalize_space(query).replace('"', " ").split(" ") if t]
    return " OR ".join(tokens[:20]) or query[:80]


def search_cases(query: str, top_k: int = 8, filters: dict | None = None) -> dict:
    query = normalize_space(query)
    filters = filters or {}
    with connect() as conn:
        chunk_rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.case_id, c.chunk_index, c.text, c.evidence_hint,
                   ca.external_id, ca.title, ca.organization, ca.regulator, ca.region,
                   ca.decision_date, ca.violation_type, ca.tags, ca.penalty_amount,
                   ca.penalty_action, ca.law_basis, ca.related_case_ids
            FROM chunks c
            JOIN cases ca ON ca.id = c.case_id
            """
        ).fetchall()
        if not chunk_rows:
            return {"query": query, "risk_tags": infer_risk_tags(query), "matches": []}

        fts_scores = _fts_scores(conn, query)
        vector_scores = _vector_scores(query, [row["text"] for row in chunk_rows])
        inferred_tags = infer_risk_tags(query)

        case_scores: dict[int, dict] = {}
        for idx, row in enumerate(chunk_rows):
            if filters and not _match_filters(row, filters):
                continue
            tag_score = _tag_score(inferred_tags, row["tags"], row["violation_type"])
            graph_score = _graph_score(conn, row["case_id"], inferred_tags)
            score = (
                0.45 * vector_scores[idx]
                + 0.30 * fts_scores.get(row["chunk_id"], 0.0)
                + 0.15 * tag_score
                + 0.10 * graph_score
            )
            current = case_scores.get(row["case_id"])
            evidence = {
                "chunk_id": row["chunk_id"],
                "chunk_index": row["chunk_index"],
                "text": row["text"],
                "evidence_hint": row["evidence_hint"],
                "score": round(score, 4),
            }
            if current is None or score > current["score"]:
                case_scores[row["case_id"]] = {
                    "case_id": row["case_id"],
                    "external_id": row["external_id"],
                    "title": row["title"],
                    "organization": row["organization"],
                    "regulator": row["regulator"],
                    "region": row["region"],
                    "decision_date": row["decision_date"],
                    "violation_type": row["violation_type"],
                    "tags": split_tags(row["tags"]),
                    "penalty_amount": row["penalty_amount"],
                    "penalty_action": row["penalty_action"],
                    "law_basis": row["law_basis"],
                    "related_case_ids": split_tags(row["related_case_ids"]),
                    "score": score,
                    "evidence": [evidence],
                    "graph_reasons": graph_reasons(conn, row["case_id"], inferred_tags),
                    "recall_path": build_recall_path(row, score, tag_score, graph_score, fts_scores.get(row["chunk_id"], 0.0), vector_scores[idx]),
                }
            else:
                current["evidence"].append(evidence)

        matches = sorted(case_scores.values(), key=lambda item: item["score"], reverse=True)[:top_k]
        for match in matches:
            match["score"] = round(match["score"], 4)
            match["evidence"] = sorted(match["evidence"], key=lambda item: item["score"], reverse=True)[:3]
        return {"query": query, "risk_tags": inferred_tags, "matches": matches}


def build_recall_path(row, score: float, tag_score: float, graph_score: float, fts_score: float, vector_score: float) -> list[dict]:
    return [
        {
            "component": "RAGFlow 本地适配",
            "step": "混合召回",
            "detail": "全文检索、TF-IDF 语义相似度和案例字段共同召回候选证据片段。",
            "score": round(score, 4),
        },
        {
            "component": "GraphRAG 本地图谱",
            "step": "关系增强",
            "detail": f"沿案例 {row['external_id']} 的风险标签、法规依据、机构、地区和关联案例边补充上下文。",
            "score": round(graph_score, 4),
        },
        {
            "component": "KAG/OpenSPG 适配",
            "step": "专业约束",
            "detail": f"将输入识别出的风险标签与案例标签/违规类型对齐，标签匹配分 {round(tag_score, 4)}。",
            "score": round(tag_score, 4),
        },
        {
            "component": "排序融合",
            "step": "证据排序",
            "detail": f"向量相似度 {round(vector_score, 4)}，全文检索分 {round(fts_score, 4)}，形成最终匹配分。",
            "score": round(score, 4),
        },
    ]


def _fts_scores(conn, query: str) -> dict[int, float]:
    try:
        rows = conn.execute(
            """
            SELECT rowid AS chunk_id, bm25(chunks_fts) AS rank
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT 80
            """,
            (_safe_fts_query(query),),
        ).fetchall()
    except Exception:
        return {}
    if not rows:
        return {}
    ranks = [abs(float(row["rank"])) for row in rows]
    max_rank = max(ranks) if ranks else 1.0
    return {int(row["chunk_id"]): 1.0 - (abs(float(row["rank"])) / (max_rank + 1e-9)) for row in rows}


def _vector_scores(query: str, texts: list[str]) -> list[float]:
    corpus = texts + [query]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    matrix = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    if sims.size == 0:
        return []
    return [float(score) for score in sims]


def _tag_score(inferred_tags: list[str], tags: str, violation_type: str) -> float:
    if not inferred_tags:
        return 0.0
    haystack = set(split_tags(tags) + split_tags(violation_type))
    overlap = len(set(inferred_tags) & haystack)
    return min(1.0, overlap / max(1, len(inferred_tags)))


def _graph_score(conn, case_id: int, inferred_tags: list[str]) -> float:
    if not inferred_tags:
        return 0.0
    placeholders = ",".join("?" for _ in inferred_tags)
    rows = conn.execute(
        f"""
        SELECT SUM(weight) AS score
        FROM graph_edges
        WHERE source_type = 'case'
          AND source_id = ?
          AND target_type = 'risk_tag'
          AND target_id IN ({placeholders})
        """,
        [str(case_id), *inferred_tags],
    ).fetchone()
    score = float(rows["score"] or 0.0)
    return min(1.0, score / max(1.0, len(inferred_tags)))


def graph_reasons(conn, case_id: int, inferred_tags: list[str]) -> list[dict]:
    if not inferred_tags:
        return []
    placeholders = ",".join("?" for _ in inferred_tags)
    rows = conn.execute(
        f"""
        SELECT relation, target_type, target_id, weight, evidence
        FROM graph_edges
        WHERE source_type = 'case'
          AND source_id = ?
          AND target_id IN ({placeholders})
        ORDER BY weight DESC
        LIMIT 5
        """,
        [str(case_id), *inferred_tags],
    ).fetchall()
    return [dict(row) for row in rows]


def _match_filters(row, filters: dict) -> bool:
    for key in ["region", "organization", "regulator", "violation_type"]:
        value = normalize_space(filters.get(key))
        if value and value not in normalize_space(row[key]):
            return False
    tags = split_tags(normalize_space(filters.get("tags")))
    if tags:
        row_tags = set(split_tags(row["tags"]) + split_tags(row["violation_type"]))
        if not set(tags) & row_tags:
            return False
    return True


def stats() -> dict:
    with connect() as conn:
        case_count = conn.execute("SELECT COUNT(*) AS n FROM cases").fetchone()["n"]
        chunk_count = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]
        edge_count = conn.execute("SELECT COUNT(*) AS n FROM graph_edges").fetchone()["n"]
        tags = conn.execute(
            """
            SELECT target_id, COUNT(*) AS n
            FROM graph_edges
            WHERE target_type = 'risk_tag'
            GROUP BY target_id
            ORDER BY n DESC
            LIMIT 20
            """
        ).fetchall()
        regulators = conn.execute(
            """
            SELECT TRIM(regulator) AS target_id, COUNT(*) AS n
            FROM cases
            WHERE regulator IS NOT NULL AND TRIM(regulator) != ''
            GROUP BY TRIM(regulator)
            ORDER BY n DESC
            LIMIT 20
            """
        ).fetchall()
    return {
        "cases": case_count,
        "chunks": chunk_count,
        "graph_edges": edge_count,
        "top_risk_tags": [dict(row) for row in tags],
        "top_regulators": [dict(row) for row in regulators],
    }
