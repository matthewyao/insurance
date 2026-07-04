from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .db import connect, rows_to_dicts
from .text import infer_risk_tags, split_tags


CASE_ID_RE = re.compile(r"CASE-\d+", re.IGNORECASE)


def retrieve_with_ragflow(query: str, top_k: int, filters: dict | None = None) -> dict | None:
    """Call RAGFlow's official retrieval API and hydrate returned chunks with local case metadata."""
    api_url = os.getenv("RAGFLOW_RETRIEVAL_URL") or f"{os.getenv('RAGFLOW_API_URL', 'http://127.0.0.1:9380')}/api/v1/retrieval"
    api_key = os.getenv("RAGFLOW_API_KEY", "")
    dataset_ids = _split_env("RAGFLOW_DATASET_ID") or _split_env("RAGFLOW_DATASET_IDS")
    document_ids = _split_env("RAGFLOW_DOCUMENT_IDS")
    if not api_url or not api_key or (not dataset_ids and not document_ids):
        return None

    payload = {
        "question": query,
        "dataset_ids": dataset_ids,
        "document_ids": document_ids,
        "page": 1,
        "page_size": max(top_k * 4, 12),
        "top_k": max(top_k * 16, 64),
        "similarity_threshold": float(os.getenv("RAGFLOW_SIMILARITY_THRESHOLD", "0.1")),
        "vector_similarity_weight": float(os.getenv("RAGFLOW_VECTOR_WEIGHT", "0.3")),
        "keyword": os.getenv("RAGFLOW_KEYWORD", "true").lower() == "true",
        "use_kg": os.getenv("RAGFLOW_USE_KG", "true").lower() == "true",
        "highlight": False,
    }
    data = _post_json(api_url, api_key, payload)
    if not data or data.get("code") != 0:
        return None

    chunks = data.get("data", {}).get("chunks", []) or []
    matches = hydrate_ragflow_chunks(chunks, top_k, filters or {})
    if not matches:
        return None
    return {"query": query, "risk_tags": infer_risk_tags(query), "matches": matches}


def hydrate_ragflow_chunks(chunks: list[dict], top_k: int, filters: dict) -> list[dict]:
    case_ids = defaultdict(list)
    for chunk in chunks:
        external_id = _extract_external_id(chunk)
        if external_id:
            case_ids[external_id].append(chunk)
    if not case_ids:
        return []

    placeholders = ",".join("?" for _ in case_ids)
    with connect() as conn:
        rows = conn.execute(
            f"""
            SELECT id AS case_id, external_id, title, organization, regulator, region,
                   decision_date, violation_type, tags, penalty_amount, penalty_action,
                   law_basis, related_case_ids
            FROM cases
            WHERE external_id IN ({placeholders})
            """,
            list(case_ids.keys()),
        ).fetchall()
    matches = []
    for row in rows_to_dicts(rows):
        if filters and not _match_filters(row, filters):
            continue
        evidence = []
        best_score = 0.0
        for index, chunk in enumerate(case_ids[row["external_id"]]):
            score = float(chunk.get("similarity") or chunk.get("score") or 0.0)
            best_score = max(best_score, score)
            evidence.append(
                {
                    "chunk_id": chunk.get("id", f"ragflow-{row['external_id']}-{index}"),
                    "chunk_index": index,
                    "text": chunk.get("content") or chunk.get("text") or "",
                    "evidence_hint": chunk.get("docnm_kwd") or chunk.get("document_name") or row["title"],
                    "score": round(score, 4),
                    "source": "RAGFlow",
                }
            )
        row["tags"] = split_tags(row.get("tags", ""))
        row["related_case_ids"] = split_tags(row.get("related_case_ids", ""))
        row["score"] = round(best_score, 4)
        row["evidence"] = sorted(evidence, key=lambda item: item["score"], reverse=True)[:3]
        row["graph_reasons"] = []
        matches.append(row)
    return sorted(matches, key=lambda item: item["score"], reverse=True)[:top_k]


def _post_json(url: str, api_key: str, payload: dict) -> dict | None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "insurance-compliance-rag",
        },
    )
    try:
        with urlopen(req, timeout=float(os.getenv("RAGFLOW_TIMEOUT", "20"))) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None


def _extract_external_id(chunk: dict) -> str:
    values = [
        chunk.get("docnm_kwd"),
        chunk.get("document_name"),
        chunk.get("doc_name"),
        chunk.get("content"),
        chunk.get("text"),
    ]
    for value in values:
        if not value:
            continue
        match = CASE_ID_RE.search(str(value))
        if match:
            return match.group(0).upper()
    return ""


def _split_env(name: str) -> list[str]:
    value = os.getenv(name, "")
    return [item.strip() for item in value.replace(";", ",").split(",") if item.strip()]


def _match_filters(row: dict, filters: dict) -> bool:
    for key in ["region", "organization", "regulator", "violation_type"]:
        value = str(filters.get(key, "")).strip()
        if value and value not in str(row.get(key, "")):
            return False
    tags = set(split_tags(str(filters.get("tags", ""))))
    if tags and not tags & set(row.get("tags", [])):
        return False
    return True
