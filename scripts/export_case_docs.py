#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.open_source import export_case_docs


def main() -> None:
    if len(sys.argv) < 3:
        print("用法: python3 scripts/export_case_docs.py <输入文件或目录> <输出目录>")
        raise SystemExit(2)
    result = export_case_docs(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
