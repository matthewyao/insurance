#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.db import reset_db
from app.ingest import import_path


def main() -> None:
    parser = argparse.ArgumentParser(description="导入保险监管处罚案例数据")
    parser.add_argument("path", help="CSV/JSONL/JSON/TXT 文件或目录")
    parser.add_argument("--reset", action="store_true", help="导入前重建本地数据库")
    args = parser.parse_args()

    if args.reset:
        reset_db()
    result = import_path(Path(args.path).expanduser())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
