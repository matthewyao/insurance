from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

from .db import connect, init_db
from .text import chunk_text, normalize_record, split_tags


SUPPORTED_SUFFIXES = {".csv", ".jsonl", ".json", ".txt", ".md"}


def read_records(path: Path) -> Iterable[dict]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            yield from csv.DictReader(fh)
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict) and isinstance(data.get("data"), list):
            yield from data["data"]
        elif isinstance(data, dict):
            yield data
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
        yield {"title": path.stem, "content": text}


def iter_input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_SUFFIXES else []
    files = []
    for child in sorted(path.rglob("*")):
        if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(child)
    return files


def insert_case(record: dict) -> tuple[int, int]:
    with connect() as conn:
        return insert_case_with_conn(conn, record)


def insert_case_with_conn(conn, record: dict) -> tuple[int, int]:
    chunks = chunk_text(record["content"])
    conn.execute(
        """
        INSERT INTO cases (
            external_id, title, decision_no, organization, regulator, region,
            decision_date, violation_type, tags, penalty_amount, penalty_action,
            law_basis, content, related_case_ids, source_file
        ) VALUES (
            :external_id, :title, :decision_no, :organization, :regulator, :region,
            :decision_date, :violation_type, :tags, :penalty_amount, :penalty_action,
            :law_basis, :content, :related_case_ids, :source_file
        )
        ON CONFLICT(external_id) DO UPDATE SET
            title=excluded.title,
            decision_no=excluded.decision_no,
            organization=excluded.organization,
            regulator=excluded.regulator,
            region=excluded.region,
            decision_date=excluded.decision_date,
            violation_type=excluded.violation_type,
            tags=excluded.tags,
            penalty_amount=excluded.penalty_amount,
            penalty_action=excluded.penalty_action,
            law_basis=excluded.law_basis,
            content=excluded.content,
            related_case_ids=excluded.related_case_ids,
            source_file=excluded.source_file
        """,
        record,
    )
    case_row = conn.execute("SELECT id FROM cases WHERE external_id = ?", (record["external_id"],)).fetchone()
    case_id = int(case_row["id"])
    old_chunk_ids = [row["id"] for row in conn.execute("SELECT id FROM chunks WHERE case_id = ?", (case_id,))]
    if old_chunk_ids:
        conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(old_chunk_id,) for old_chunk_id in old_chunk_ids])
    conn.execute("DELETE FROM chunks WHERE case_id = ?", (case_id,))
    conn.execute("DELETE FROM graph_edges WHERE source_type = 'case' AND source_id = ?", (str(case_id),))
    for idx, text in enumerate(chunks):
        chunk_cursor = conn.execute(
            "INSERT INTO chunks(case_id, chunk_index, text, evidence_hint) VALUES (?, ?, ?, ?)",
            (case_id, idx, text, f"{record['title']}#片段{idx + 1}"),
        )
        chunk_id = int(chunk_cursor.lastrowid)
        conn.execute(
            """
            INSERT INTO chunks_fts(rowid, text, title, organization, violation_type, tags)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                text,
                record["title"],
                record["organization"],
                record["violation_type"],
                record["tags"],
            ),
        )
    upsert_graph_edges(conn, case_id, record)
    return case_id, len(chunks)


def upsert_graph_edges(conn, case_id: int, record: dict) -> None:
    case_key = str(case_id)
    tags = split_tags(record.get("tags", "")) + split_tags(record.get("violation_type", ""))
    for tag in sorted(set(tags)):
        add_edge(conn, "case", case_key, "涉及违规类型", "risk_tag", tag, 1.2, record["title"])
    for field, relation, target_type in [
        ("organization", "处罚对象", "organization"),
        ("regulator", "处罚机关", "regulator"),
        ("region", "发生地区", "region"),
        ("law_basis", "依据条款", "law"),
    ]:
        value = str(record.get(field) or "").strip()
        if value:
            add_edge(conn, "case", case_key, relation, target_type, value, 1.0, record["title"])
    for related in split_tags(record.get("related_case_ids", "")):
        add_edge(conn, "case", case_key, "关联案例", "external_case", related, 1.5, record["title"])


def add_edge(conn, source_type, source_id, relation, target_type, target_id, weight, evidence) -> None:
    conn.execute(
        """
        INSERT OR IGNORE INTO graph_edges(
            source_type, source_id, relation, target_type, target_id, weight, evidence
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (source_type, source_id, relation, target_type, target_id, weight, evidence),
    )


def import_path(path: Path) -> dict:
    init_db()
    files = iter_input_files(path)
    imported_cases = 0
    imported_chunks = 0
    errors: list[str] = []
    with connect() as conn:
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -200000")
        conn.execute("BEGIN")
        try:
            for file_path in files:
                try:
                    for raw in read_records(file_path):
                        record = normalize_record(raw, source_file=str(file_path))
                        _, chunk_count = insert_case_with_conn(conn, record)
                        imported_cases += 1
                        imported_chunks += chunk_count
                except Exception as exc:
                    errors.append(f"{file_path}: {exc}")
            conn.execute(
                "INSERT INTO import_runs(source_path, imported_cases, imported_chunks) VALUES (?, ?, ?)",
                (str(path), imported_cases, imported_chunks),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        conn.execute("PRAGMA optimize")
    return {
        "source_path": str(path),
        "files": [str(file_path) for file_path in files],
        "imported_cases": imported_cases,
        "imported_chunks": imported_chunks,
        "errors": errors,
    }
