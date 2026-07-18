#!/usr/bin/env python3
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))


def load_runtime_env() -> None:
    env_path = ROOT_DIR / "open-source-stack" / "runtime.env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def load_remote_embedding_credentials() -> None:
    """从本地凭据 CSV 注入远程 Embedding 配置，不把 API Key 写入仓库。"""
    raw_path = os.getenv("COMPETITION_REMOTE_EMBEDDING_CREDENTIAL_CSV", "").strip()
    if not raw_path:
        return
    credential_path = Path(raw_path).expanduser()
    if not credential_path.is_absolute():
        credential_path = ROOT_DIR / credential_path
    if not credential_path.exists():
        raise RuntimeError(f"Embedding 凭据 CSV 不存在: {credential_path}")

    with credential_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    credentials = {
        row[0].strip(): row[1].strip()
        for row in rows
        if len(row) >= 2 and row[0].strip()
    }
    provider = os.getenv("COMPETITION_REMOTE_EMBEDDING_PROVIDER", "dashscope").strip().lower()
    url_field = "openAiCompatible" if provider == "openai" else "dashScope"
    api_key = credentials.get("apiKey", "")
    base_url = credentials.get(url_field, "")
    if not api_key:
        raise RuntimeError(f"Embedding 凭据 CSV 缺少 apiKey: {credential_path}")
    if provider in {"dashscope", "openai"} and not base_url:
        raise RuntimeError(f"Embedding 凭据 CSV 缺少 {url_field}: {credential_path}")

    os.environ.setdefault("COMPETITION_REMOTE_EMBEDDING_API_KEY", api_key)
    if base_url:
        os.environ.setdefault("COMPETITION_REMOTE_EMBEDDING_URL", base_url)

load_runtime_env()
load_remote_embedding_credentials()

from app.config import APP_HOST, APP_PORT


if __name__ == "__main__":
    uvicorn.run("app.server:app", host=APP_HOST, port=APP_PORT, reload=False)
