from __future__ import annotations

import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
UPLOAD_DIR = DATA_DIR / "uploads"
RISK_TAG_DATA_PATH = DATA_DIR / "risk_tags.json"
OUTPUT_DIR = ROOT_DIR / "outputs"
STATIC_DIR = ROOT_DIR / "static"

DATABASE_PATH = Path(os.getenv("DATABASE_PATH", DATA_DIR / "compliance.db"))
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = ROOT_DIR / DATABASE_PATH

APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = int(os.getenv("APP_PORT", "8010"))
TOP_K = int(os.getenv("TOP_K", "8"))
APP_ACCESS_KEY = os.getenv("APP_ACCESS_KEY", "").strip()
APP_ACCESS_COOKIE_NAME = os.getenv("APP_ACCESS_COOKIE_NAME", "insurance_rag_access")


def ensure_dirs() -> None:
    for path in [DATA_DIR, RAW_DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, STATIC_DIR]:
        path.mkdir(parents=True, exist_ok=True)
