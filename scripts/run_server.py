#!/usr/bin/env python3
from __future__ import annotations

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


import os

load_runtime_env()

from app.config import APP_HOST, APP_PORT


if __name__ == "__main__":
    uvicorn.run("app.server:app", host=APP_HOST, port=APP_PORT, reload=False)
