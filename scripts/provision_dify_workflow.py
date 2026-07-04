#!/usr/bin/env python3
from __future__ import annotations

import base64
import json
import os
import sys
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT_DIR = Path(__file__).resolve().parents[1]
RUNTIME_ENV = ROOT_DIR / "open-source-stack" / "runtime.env"


def load_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if RUNTIME_ENV.exists():
        for raw in RUNTIME_ENV.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def request_json(opener, url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    body = None
    req_headers = dict(headers or {})
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = Request(url, data=body, method=method, headers=req_headers)
    try:
        with opener.open(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers), json.loads(raw) if raw else None
    except HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            detail = json.loads(raw)
        except json.JSONDecodeError:
            detail = raw
        raise RuntimeError(f"{method} {url} failed: {err.code} {detail}") from err


def csrf_from_cookie(cookies: CookieJar) -> str:
    for cookie in cookies:
        if cookie.name == "csrf_token":
            return cookie.value
    return ""


def workflow_graph(control_url: str) -> dict:
    return {
        "edges": [
            {
                "id": "start-to-audit",
                "source": "start_node",
                "sourceHandle": "source",
                "target": "audit_node",
                "targetHandle": "target",
                "type": "custom",
                "zIndex": 0,
                "data": {
                    "isInIteration": False,
                    "isInLoop": False,
                    "sourceType": "start",
                    "targetType": "http-request",
                },
            },
            {
                "id": "audit-to-end",
                "source": "audit_node",
                "sourceHandle": "source",
                "target": "end_node",
                "targetHandle": "target",
                "type": "custom",
                "zIndex": 0,
                "data": {
                    "isInIteration": False,
                    "isInLoop": False,
                    "sourceType": "http-request",
                    "targetType": "end",
                },
            },
        ],
        "nodes": [
            {
                "id": "start_node",
                "type": "custom",
                "width": 244,
                "height": 90,
                "position": {"x": 30, "y": 227},
                "positionAbsolute": {"x": 30, "y": 227},
                "sourcePosition": "right",
                "targetPosition": "left",
                "data": {
                    "title": "输入审查材料",
                    "desc": "",
                    "type": "start",
                    "selected": False,
                    "variables": [
                        {
                            "label": "保险业务/处罚材料",
                            "variable": "audit_text",
                            "type": "paragraph",
                            "required": True,
                            "max_length": None,
                            "options": [],
                        }
                    ],
                },
            },
            {
                "id": "audit_node",
                "type": "custom",
                "width": 244,
                "height": 155,
                "position": {"x": 334, "y": 227},
                "positionAbsolute": {"x": 334, "y": 227},
                "sourcePosition": "right",
                "targetPosition": "left",
                "data": {
                    "title": "调用组合审查引擎",
                    "desc": "Dify 通过 HTTP 调用 RAGFlow + GraphRAG + KAG/OpenSPG 的本地组合审查服务。",
                    "type": "http-request",
                    "method": "POST",
                    "url": control_url,
                    "authorization": {"type": "no-auth", "config": None},
                    "headers": "Content-Type: application/json",
                    "params": "",
                    "body": {
                        "type": "json",
                        "data": '{"text":"{{#start_node.audit_text#}}","top_k":5}',
                    },
                    "timeout": {"connect": 10, "read": 60, "write": 10},
                    "retry_config": {
                        "enabled": False,
                        "max_retries": 1,
                        "retry_interval": 1000,
                        "exponential_backoff": {
                            "enabled": False,
                            "multiplier": 2,
                            "max_interval": 10000,
                        },
                    },
                    "selected": False,
                },
            },
            {
                "id": "end_node",
                "type": "custom",
                "width": 244,
                "height": 119,
                "position": {"x": 638, "y": 227},
                "positionAbsolute": {"x": 638, "y": 227},
                "sourcePosition": "right",
                "targetPosition": "left",
                "data": {
                    "title": "输出审查结果",
                    "desc": "",
                    "type": "end",
                    "selected": False,
                    "outputs": [
                        {
                            "variable": "audit_result",
                            "value_selector": ["audit_node", "body"],
                            "value_type": "string",
                        },
                        {
                            "variable": "status_code",
                            "value_selector": ["audit_node", "status_code"],
                            "value_type": "number",
                        },
                    ],
                },
            },
        ],
        "viewport": {"x": 0, "y": 0, "zoom": 0.7},
    }


def workflow_features() -> dict:
    return {
        "file_upload": {"enabled": False},
        "opening_statement": "",
        "retriever_resource": {"enabled": False},
        "sensitive_word_avoidance": {"enabled": False},
        "speech_to_text": {"enabled": False},
        "suggested_questions": [],
        "suggested_questions_after_answer": {"enabled": False},
        "text_to_speech": {"enabled": False},
    }


def main() -> int:
    env = load_env()
    base_url = env.get("DIFY_WEB_URL", "http://127.0.0.1:8089").rstrip("/")
    email = env.get("DIFY_ADMIN_EMAIL", "insurance-admin@example.com")
    password = env.get("DIFY_ADMIN_PASSWORD", "InsuranceRag@2026")
    app_id = env.get("DIFY_APP_ID", "")
    if not app_id:
        raise RuntimeError("DIFY_APP_ID is missing from open-source-stack/runtime.env")

    control_url = os.getenv(
        "DIFY_CONTROL_AUDIT_URL",
        env.get("DIFY_CONTROL_AUDIT_URL", "http://host.docker.internal:8010/api/audit"),
    )

    cookies = CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookies))
    encoded_password = base64.b64encode(password.encode("utf-8")).decode("ascii")
    request_json(
        opener,
        urljoin(base_url + "/", "console/api/login"),
        method="POST",
        payload={
            "email": email,
            "password": encoded_password,
            "remember_me": True,
            "language": "zh-Hans",
        },
    )

    headers = {"X-CSRF-Token": csrf_from_cookie(cookies)}
    sync_payload = {
        "graph": workflow_graph(control_url),
        "features": workflow_features(),
        "hash": None,
        "environment_variables": [],
        "conversation_variables": [],
    }
    _, _, sync_result = request_json(
        opener,
        f"{base_url}/console/api/apps/{app_id}/workflows/draft",
        method="POST",
        payload=sync_payload,
        headers=headers,
    )
    _, _, publish_result = request_json(
        opener,
        f"{base_url}/console/api/apps/{app_id}/workflows/publish",
        method="POST",
        payload={"marked_name": "保险案例匹配工作流", "marked_comment": "调用本地组合审查引擎"},
        headers=headers,
    )

    print(json.dumps({
        "app_id": app_id,
        "control_url": control_url,
        "sync": sync_result,
        "publish": publish_result,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
