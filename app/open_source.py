from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .config import OUTPUT_DIR, RAW_DATA_DIR, ROOT_DIR
from .ingest import iter_input_files, read_records
from .text import normalize_record


COMPONENTS = [
    {
        "id": "ragflow",
        "name": "RAGFlow",
        "role": "文档解析、知识库、混合检索、RAG 服务",
        "repo": "https://github.com/infiniflow/ragflow",
        "local_path": "vendor/ragflow",
        "license": "Apache-2.0",
        "default_url": os.getenv("RAGFLOW_WEB_URL", "http://127.0.0.1:8088"),
        "api_url": os.getenv("RAGFLOW_API_URL", "http://127.0.0.1:9380"),
        "health_urls": [
            os.getenv("RAGFLOW_WEB_URL", "http://127.0.0.1:8088"),
            os.getenv("RAGFLOW_API_URL", "http://127.0.0.1:9380") + "/",
        ],
        "start_script": "open-source-stack/start_ragflow.sh",
    },
    {
        "id": "dify",
        "name": "Dify",
        "role": "Agent 工作流、模型编排、应用发布",
        "repo": "https://github.com/langgenius/dify",
        "local_path": "vendor/dify",
        "license": "Dify Open Source License，商用有限制",
        "default_url": os.getenv("DIFY_WEB_URL", "http://127.0.0.1:8089"),
        "health_urls": [os.getenv("DIFY_WEB_URL", "http://127.0.0.1:8089")],
        "start_script": "open-source-stack/start_dify.sh",
    },
    {
        "id": "kag",
        "name": "KAG/OpenSPG",
        "role": "专业知识增强、逻辑推理、图谱检索",
        "repo": "https://github.com/OpenSPG/KAG",
        "local_path": "vendor/KAG",
        "license": "Apache-2.0",
        "default_url": os.getenv("KAG_WEB_URL", "http://127.0.0.1:8887"),
        "health_urls": [os.getenv("KAG_WEB_URL", "http://127.0.0.1:8887")],
        "start_script": "open-source-stack/start_kag_product.sh",
    },
    {
        "id": "graphrag",
        "name": "Microsoft GraphRAG",
        "role": "图增强索引、关系发现、多跳摘要",
        "repo": "https://github.com/microsoft/graphrag",
        "local_path": "vendor/graphrag",
        "license": "MIT",
        "default_url": "",
        "cli_path": ".venv-graphrag/bin/graphrag",
        "start_script": "",
    },
]


def docker_status() -> dict:
    docker = shutil.which("docker")
    return {
        "installed": bool(docker),
        "path": docker or "",
        "note": "" if docker else "当前机器未检测到 Docker，官方容器栈不能直接启动。",
    }


def component_status() -> dict:
    docker = docker_status()
    items = []
    for component in COMPONENTS:
        path = ROOT_DIR / component["local_path"]
        item = dict(component)
        item["local_path_abs"] = str(path)
        item["source_ready"] = (path / ".git").exists() or path.exists()
        item["head"] = read_git_head(path)
        item["service_ready"], item["service_detail"] = probe_component(component)
        item["deployment_ready"] = docker["installed"] if component["start_script"] else item["source_ready"]
        items.append(item)
    return {"docker": docker, "components": items}


def probe_component(component: dict) -> tuple[bool, str]:
    urls = [url for url in component.get("health_urls", []) if url]
    if urls:
        for url in urls:
            if probe_http(url):
                return True, f"已探测到服务入口：{url}"
        return False, "未探测到服务入口：" + "，".join(urls)

    cli_path = component.get("cli_path")
    if cli_path:
        path = ROOT_DIR / cli_path
        if path.exists():
            return True, f"已探测到本地 CLI：{path}"
        return False, f"未探测到本地 CLI：{path}"

    url = component.get("default_url", "")
    if url:
        return (True, f"已探测到服务入口：{url}") if probe_http(url) else (False, f"未探测到服务入口：{url}")
    return False, "无常驻服务入口，按源码/CLI 方式集成。"


def read_git_head(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        pass
    head_path = path / ".git" / "HEAD"
    if not head_path.exists():
        return ""
    head = head_path.read_text(encoding="utf-8").strip()
    if head.startswith("ref: "):
        ref_path = path / ".git" / head.replace("ref: ", "")
        if ref_path.exists():
            return ref_path.read_text(encoding="utf-8").strip()[:7]
    return head[:7]


def probe_http(url: str) -> bool:
    if not url:
        return False
    try:
        req = Request(url, headers={"User-Agent": "insurance-compliance-rag"})
        with urlopen(req, timeout=1.2) as response:
            return 200 <= response.status < 500
    except Exception:
        return False


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def export_case_docs(input_path: Path = RAW_DATA_DIR, output_dir: Path | None = None) -> dict:
    output_dir = output_dir or (OUTPUT_DIR / "case_docs")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    count = 0
    for file_path in iter_input_files(input_path):
        for raw in read_records(file_path):
            record = normalize_record(raw, source_file=str(file_path))
            count += 1
            doc_name = f"{count:05d}_{safe_name(record['external_id'])}.md"
            doc_path = output_dir / doc_name
            doc_path.write_text(render_case_doc(record), encoding="utf-8")
            manifest.append({"file": doc_name, **record})
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "exported": count,
        "manifest": str(manifest_path),
        "targets": ["RAGFlow 文档上传", "GraphRAG input 文档目录", "KAG 知识构建语料"],
    }


def render_case_doc(record: dict) -> str:
    lines = [
        f"# {record['title']}",
        "",
        f"- 案例编号: {record['external_id']}",
        f"- 处罚决定书文号: {record['decision_no']}",
        f"- 被处罚机构: {record['organization']}",
        f"- 监管机关: {record['regulator']}",
        f"- 地区: {record['region']}",
        f"- 处罚日期: {record['decision_date']}",
        f"- 违规类型: {record['violation_type']}",
        f"- 风险标签: {record['tags']}",
        f"- 罚款金额: {record['penalty_amount']}",
        f"- 处罚措施: {record['penalty_action']}",
        f"- 处罚依据: {record['law_basis']}",
        f"- 关联案例: {record['related_case_ids']}",
        "",
        "## 处罚决定书正文",
        "",
        record["content"],
        "",
    ]
    return "\n".join(lines)


def safe_name(value: str) -> str:
    keep = []
    for char in value:
        if char.isalnum() or char in {"-", "_"}:
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep).strip("_")[:80] or "case"
