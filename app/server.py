from __future__ import annotations

import hashlib
import hmac
import json
import random
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import APP_ACCESS_COOKIE_NAME, APP_ACCESS_KEY, OUTPUT_DIR, RAW_DATA_DIR, STATIC_DIR, TOP_K, ensure_dirs
from .composite import audit_with_composite_engine
from .competition import (
    DEFAULT_COMPETITION_DIR,
    DEFAULT_SUBMISSION_PATH,
    competition_overview,
    competition_search,
    data_paths,
    evaluate_training_set,
    generate_submission,
    import_competition_data,
    list_competition_cases,
    read_jsonl,
)
from .db import init_db, reset_db, rows_to_dicts, connect
from .dashboard import dashboard_stats
from .ingest import import_path
from .open_source import component_status, export_case_docs
from .retrieval import search_cases, stats
from .risk_tags import risk_tag_catalog
from .text import split_tags
from .workflow import audit_text


class ImportRequest(BaseModel):
    path: str = Field(default=str(RAW_DATA_DIR), description="CSV/JSONL/JSON/TXT 文件或目录路径")
    reset: bool = False


class SearchRequest(BaseModel):
    query: str
    top_k: int = TOP_K
    filters: dict = Field(default_factory=dict)


class AuditRequest(BaseModel):
    text: str
    top_k: int = TOP_K
    filters: dict = Field(default_factory=dict)
    engine: str = Field(default="composite", description="composite/local/ragflow/dify/kag/graphrag")


class ExportDocsRequest(BaseModel):
    input_path: str = str(RAW_DATA_DIR)
    output_dir: str = str(OUTPUT_DIR / "case_docs")


class CompetitionImportRequest(BaseModel):
    data_dir: str = str(DEFAULT_COMPETITION_DIR)
    reset: bool = True


class CompetitionEvaluateRequest(BaseModel):
    data_dir: str = str(DEFAULT_COMPETITION_DIR)
    top_k: int = 5
    limit: int = 0
    dataset: str = "train"


class CompetitionSearchRequest(BaseModel):
    query_text: str
    data_dir: str = str(DEFAULT_COMPETITION_DIR)
    top_k: int = 5


class CompetitionTestRecallRequest(BaseModel):
    data_dir: str = str(DEFAULT_COMPETITION_DIR)
    question_id: str = ""
    query_text: str = ""
    top_k: int = 5


class CompetitionSubmissionRequest(BaseModel):
    data_dir: str = str(DEFAULT_COMPETITION_DIR)
    output_path: str = str(DEFAULT_SUBMISSION_PATH)
    top_k: int = 3


class AccessKeyRequest(BaseModel):
    key: str = ""


ensure_dirs()
init_db()

app = FastAPI(title="Insurance Compliance Knowledge RAG", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _access_required() -> bool:
    return bool(APP_ACCESS_KEY)


def _access_session_token() -> str:
    return hashlib.sha256(APP_ACCESS_KEY.encode("utf-8")).hexdigest()


def _has_access(request: Request) -> bool:
    if not _access_required():
        return True
    header_key = request.headers.get("x-access-key", "")
    if header_key and hmac.compare_digest(header_key, APP_ACCESS_KEY):
        return True
    cookie_token = request.cookies.get(APP_ACCESS_COOKIE_NAME, "")
    return bool(cookie_token) and hmac.compare_digest(cookie_token, _access_session_token())


def _requires_access(path: str) -> bool:
    public_paths = {
        "/",
        "/app",
        "/app/",
        "/login",
        "/admin",
        "/admin/",
        "/favicon.ico",
        "/api/access/status",
        "/api/access/verify",
        "/api/access/logout",
    }
    if path in public_paths:
        return False
    if path.startswith("/api/"):
        return True
    if path.startswith("/static/") and path.endswith((".html", ".htm")):
        return True
    return False


def _clean_text(value) -> str:
    return " ".join(str(value or "").split())


def _load_test_questions(data_dir: str) -> list[dict]:
    paths = data_paths(data_dir)
    source = paths["test"]
    rows = read_jsonl(source)
    if not rows and paths["test_alt"].exists():
        source = paths["test_alt"]
        rows = read_jsonl(source)
    if not rows:
        raise HTTPException(status_code=404, detail=f"测试集文件不存在或为空: {source}")

    questions = []
    for index, row in enumerate(rows, start=1):
        question_id = _clean_text(row.get("question_id") or row.get("query_id") or f"QT{index:03d}")
        questions.append(
            {
                "question_id": question_id,
                "task_type": _clean_text(row.get("task_type") or "retrieval"),
                "scene": _clean_text(row.get("scene")),
                "query_text": _clean_text(row.get("query_text")),
                "instruction": _clean_text(row.get("instruction")),
            }
        )
    return questions


@app.middleware("http")
async def require_access_key(request: Request, call_next):
    if _requires_access(request.url.path) and not _has_access(request):
        return JSONResponse({"detail": "需要访问密钥"}, status_code=401)
    return await call_next(request)


@app.get("/")
def index():
    # IP 根路径直接进入管理后台首页。
    return FileResponse(STATIC_DIR / "app.html")


@app.get("/app")
def app_console():
    # 兼容旧书签，统一收敛到根路径。
    return RedirectResponse(url="/", status_code=307)


@app.get("/app/")
def app_console_slash():
    return RedirectResponse(url="/", status_code=307)


@app.get("/login")
def login_portal():
    # 独立登录页（保留备用入口）
    return FileResponse(STATIC_DIR / "portal.html")


@app.get("/admin")
def admin():
    return FileResponse(STATIC_DIR / "admin.html")


@app.get("/admin/")
def admin_slash():
    return FileResponse(STATIC_DIR / "admin.html")


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/access/status")
def access_status(request: Request):
    return {"required": _access_required(), "authenticated": _has_access(request)}


@app.post("/api/access/verify")
def access_verify(request: AccessKeyRequest):
    if not _access_required():
        return {"ok": True, "required": False}
    if not hmac.compare_digest(request.key.strip(), APP_ACCESS_KEY):
        raise HTTPException(status_code=401, detail="访问密钥不正确")
    response = JSONResponse({"ok": True, "required": True})
    response.set_cookie(
        key=APP_ACCESS_COOKIE_NAME,
        value=_access_session_token(),
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    return response


@app.post("/api/access/logout")
def access_logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(APP_ACCESS_COOKIE_NAME)
    return response


@app.get("/api/health")
def health():
    return {"ok": True, "service": "insurance-compliance-rag"}


@app.get("/api/stats")
def get_stats():
    return stats()


@app.get("/api/risk-tags")
def get_risk_tags():
    """附件 Sheet 2 的完整风险标签目录及其案例覆盖情况。"""
    return risk_tag_catalog()


@app.get("/api/stats/dashboard")
def get_dashboard_stats():
    """运营控制台真实聚合数据（省份分布/风险标签/机构/处罚金额/最新案例）。"""
    return dashboard_stats()


@app.get("/api/integrations/status")
def integrations_status():
    return component_status()


@app.get("/api/competition/overview")
def competition_overview_api(data_dir: str = str(DEFAULT_COMPETITION_DIR)):
    return competition_overview(data_dir)


@app.post("/api/competition/import")
def competition_import_api(request: CompetitionImportRequest):
    try:
        return import_competition_data(request.data_dir, reset=request.reset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/competition/evaluate")
def competition_evaluate_api(request: CompetitionEvaluateRequest):
    return evaluate_training_set(request.data_dir, top_k=request.top_k, limit=request.limit, dataset=request.dataset)


@app.post("/api/competition/search")
def competition_search_api(request: CompetitionSearchRequest):
    if not request.query_text.strip():
        raise HTTPException(status_code=400, detail="query_text 不能为空")
    return competition_search(request.query_text, top_k=request.top_k, data_dir=request.data_dir)


@app.get("/api/competition/test-questions")
def competition_test_questions_api(
    data_dir: str = str(DEFAULT_COMPETITION_DIR),
    page: int = 1,
    page_size: int = 12,
    query: str = "",
    question_id: str = "",
):
    questions = _load_test_questions(data_dir)
    filtered = questions

    needle = _clean_text(query).lower()
    if needle:
        filtered = [
            item
            for item in filtered
            if needle
            in " ".join(
                [
                    item.get("question_id", ""),
                    item.get("task_type", ""),
                    item.get("scene", ""),
                    item.get("query_text", ""),
                    item.get("instruction", ""),
                ]
            ).lower()
        ]

    locator = _clean_text(question_id).lower()
    if locator:
        exact = [item for item in filtered if item.get("question_id", "").lower() == locator]
        filtered = exact or [item for item in filtered if locator in item.get("question_id", "").lower()]

    page_size = max(5, min(int(page_size or 12), 50))
    total = len(filtered)
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = max(1, min(int(page or 1), total_pages))
    start = (page - 1) * page_size
    return {
        "items": filtered[start : start + page_size],
        "total": total,
        "all_total": len(questions),
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@app.post("/api/competition/test-questions/recall")
def competition_test_question_recall_api(request: CompetitionTestRecallRequest):
    questions = _load_test_questions(request.data_dir)
    question = None
    question_id = _clean_text(request.question_id)
    if question_id:
        for item in questions:
            if item.get("question_id") == question_id:
                question = item
                break
        if question is None:
            raise HTTPException(status_code=404, detail=f"测试题不存在: {question_id}")

    query_text = _clean_text(question.get("query_text") if question else request.query_text)
    if not query_text:
        raise HTTPException(status_code=400, detail="query_text 不能为空")

    top_k = max(1, min(int(request.top_k or 5), 10))
    result = competition_search(query_text, top_k=top_k, data_dir=request.data_dir)
    result["question"] = question or {
        "question_id": question_id,
        "task_type": "retrieval",
        "scene": "",
        "query_text": query_text,
        "instruction": "",
    }
    result["output_spec"] = [
        "风险违规类型/风险标签",
        "相似处罚案例",
        "相似召回案例的原因",
        "证据片段",
        "整改建议",
    ]
    return result


@app.get("/api/competition/cases")
def competition_cases_api(limit: int = 50, risk_tag: str = "", query: str = "", offset: int = 0):
    return list_competition_cases(limit=limit, risk_tag=risk_tag, query=query, offset=offset)


@app.post("/api/competition/submission/generate")
def competition_submission_api(request: CompetitionSubmissionRequest):
    return generate_submission(request.data_dir, request.output_path, top_k=request.top_k)


@app.get("/api/competition/submission/download")
def competition_submission_download(path: str = str(DEFAULT_SUBMISSION_PATH)):
    output = Path(path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    if not output.exists():
        raise HTTPException(status_code=404, detail=f"提交文件不存在: {output}")
    return FileResponse(output, filename=output.name, media_type="application/jsonl")


@app.post("/api/import")
def import_data(request: ImportRequest):
    path = Path(request.path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"路径不存在: {path}")
    if request.reset:
        reset_db()
    return import_path(path)


@app.post("/api/import/sample")
def import_sample(reset: bool = True):
    if reset:
        reset_db()
    return import_path(RAW_DATA_DIR / "sample_cases.csv")


@app.get("/api/samples/audit/random")
def random_audit_sample(kind: str = "all"):
    sample_path = RAW_DATA_DIR / "sample_audit_inputs.json"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"样例材料不存在: {sample_path}")
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    if kind != "all":
        samples = [sample for sample in samples if sample.get("kind") == kind]
    if not samples:
        raise HTTPException(status_code=404, detail=f"没有可用样例: {kind}")
    return random.choice(samples)


@app.post("/api/integrations/export-docs")
def export_docs(request: ExportDocsRequest):
    input_path = Path(request.input_path).expanduser()
    output_dir = Path(request.output_dir).expanduser()
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"路径不存在: {input_path}")
    return export_case_docs(input_path, output_dir)


@app.post("/api/search")
def search(request: SearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    result = search_cases(request.query, top_k=request.top_k, filters=request.filters)
    result["route_trace"] = [
        {
            "component": "RAGFlow 本地适配",
            "mode": "local-hybrid",
            "action": "使用 SQLite FTS 全文检索、TF-IDF 语义召回、风险标签和图谱边融合排序。",
            "note": "仅做检索时不经过 Dify 工作流；结果中的每个案例会展示召回路径。",
        },
        {
            "component": "GraphRAG/KAG 本地图谱",
            "mode": "local-graph",
            "action": "沿风险标签、法规依据、机构、地区、关联案例边解释召回原因。",
            "note": "OpenSPG Neo4j 中也已写入同一批案例图谱。",
        },
    ]
    return result


@app.post("/api/audit")
def audit(request: AuditRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="text 不能为空")
    if request.engine == "local":
        result = audit_text(request.text, top_k=request.top_k, filters=request.filters)
        result["engine"] = "local"
        result["route_trace"] = [
            {
                "component": "Local",
                "mode": "local",
                "action": "使用本地检索、图谱和审查工作流直接完成匹配筛查。",
                "note": "未经过组合路由。",
            }
        ]
        return result
    return audit_with_composite_engine(
        request.text,
        top_k=request.top_k,
        filters=request.filters,
        requested_engine=request.engine,
    )


@app.get("/api/cases")
def list_cases(limit: int = 20):
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, external_id, title, organization, regulator, region,
                   decision_date, violation_type, tags, penalty_amount
            FROM cases
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {"items": rows_to_dicts(rows)}


@app.get("/api/cases/{case_ref}")
def get_case(case_ref: str):
    with connect() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM cases
            WHERE external_id = ? OR id = ?
            """,
            (case_ref, int(case_ref) if case_ref.isdigit() else -1),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"案例不存在: {case_ref}")
        case = dict(row)
        chunks = rows_to_dicts(
            conn.execute(
                """
                SELECT id, chunk_index, text, evidence_hint
                FROM chunks
                WHERE case_id = ?
                ORDER BY chunk_index
                """,
                (case["id"],),
            ).fetchall()
        )
        outgoing = rows_to_dicts(
            conn.execute(
                """
                SELECT relation, target_type, target_id, weight, evidence
                FROM graph_edges
                WHERE source_type = 'case' AND source_id = ?
                ORDER BY relation, target_type, target_id
                """,
                (str(case["id"]),),
            ).fetchall()
        )
        incoming = rows_to_dicts(
            conn.execute(
                """
                SELECT source_type, source_id, relation, target_type, target_id, weight, evidence
                FROM graph_edges
                WHERE target_type = 'external_case' AND target_id = ?
                ORDER BY relation, source_id
                LIMIT 50
                """,
                (case["external_id"],),
            ).fetchall()
        )
    case["tags"] = split_tags(case.get("tags", ""))
    case["related_case_ids"] = split_tags(case.get("related_case_ids", ""))
    return {"case": case, "chunks": chunks, "outgoing_edges": outgoing, "incoming_edges": incoming}


@app.get("/api/graph")
def graph(limit_cases: int = 80, case_ref: str = ""):
    limit_cases = max(10, min(limit_cases, 120))
    with connect() as conn:
        if case_ref:
            root = conn.execute(
                "SELECT id, external_id, title, violation_type, tags, region, organization, law_basis FROM cases WHERE external_id = ? OR id = ?",
                (case_ref, int(case_ref) if case_ref.isdigit() else -1),
            ).fetchone()
            if root is None:
                raise HTTPException(status_code=404, detail=f"案例不存在: {case_ref}")
            case_ids = {int(root["id"])}
            for edge in conn.execute(
                "SELECT target_type, target_id FROM graph_edges WHERE source_type = 'case' AND source_id = ?",
                (str(root["id"]),),
            ):
                if edge["target_type"] == "external_case":
                    related = conn.execute("SELECT id FROM cases WHERE external_id = ?", (edge["target_id"],)).fetchone()
                    if related:
                        case_ids.add(int(related["id"]))
            for edge in conn.execute(
                "SELECT source_id FROM graph_edges WHERE target_type = 'external_case' AND target_id = ?",
                (root["external_id"],),
            ):
                case_ids.add(int(edge["source_id"]))
            placeholders = ",".join("?" for _ in case_ids)
            cases = conn.execute(
                f"""
                SELECT id, external_id, title, violation_type, tags, region, organization, law_basis
                FROM cases
                WHERE id IN ({placeholders})
                ORDER BY id
                """,
                list(case_ids),
            ).fetchall()
        else:
            cases = conn.execute(
                """
                SELECT id, external_id, title, violation_type, tags, region, organization, law_basis
                FROM cases
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit_cases,),
            ).fetchall()
        return build_graph_payload(conn, cases, root_external_id=case_ref or "")


def build_graph_payload(conn, cases, root_external_id: str = "") -> dict:
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    allowed_case_internal_ids = {str(row["id"]) for row in cases}
    allowed_case_external_ids = {row["external_id"] for row in cases}

    def add_node(node_id: str, label: str, node_type: str, **extra):
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, "label": label, "type": node_type, **extra}

    def add_edge(source: str, target: str, relation: str, weight: float = 1.0):
        if source in nodes and target in nodes:
            edges.append({"source": source, "target": target, "relation": relation, "weight": weight})

    for row in cases:
        add_node(
            f"case:{row['external_id']}",
            row["external_id"],
            "case",
            title=row["title"],
            violation_type=row["violation_type"],
            root=(row["external_id"] == root_external_id),
        )
        for tag in split_tags(row["tags"]):
            tag_id = f"risk:{tag}"
            add_node(tag_id, tag, "risk_tag")
            add_edge(f"case:{row['external_id']}", tag_id, "涉及违规类型", 1.2)
        for value, node_type, relation in [
            (row["region"], "region", "发生地区"),
            (row["organization"], "organization", "处罚对象"),
            (row["law_basis"], "law", "依据条款"),
        ]:
            if value:
                node_id = f"{node_type}:{value}"
                add_node(node_id, value, node_type)
                add_edge(f"case:{row['external_id']}", node_id, relation, 1.0)

    edge_rows = conn.execute(
        """
        SELECT source_id, relation, target_type, target_id, weight
        FROM graph_edges
        WHERE source_type = 'case'
          AND source_id IN ({})
        ORDER BY weight DESC, relation
        """.format(",".join("?" for _ in allowed_case_internal_ids)),
        list(allowed_case_internal_ids),
    ).fetchall() if allowed_case_internal_ids else []

    id_map = {}
    for row in cases:
        id_map[str(row["id"])] = row["external_id"]
    for edge in edge_rows:
        source_external_id = id_map.get(str(edge["source_id"]))
        if not source_external_id:
            continue
        if edge["target_type"] == "external_case" and edge["target_id"] in allowed_case_external_ids:
            add_edge(f"case:{source_external_id}", f"case:{edge['target_id']}", edge["relation"], float(edge["weight"] or 1.0))

    return {
        "nodes": list(nodes.values()),
        "edges": edges[:1200],
        "legend": {
            "case": "处罚案例",
            "risk_tag": "风险标签",
            "law": "法规依据",
            "region": "地区",
            "organization": "机构",
        },
    }
