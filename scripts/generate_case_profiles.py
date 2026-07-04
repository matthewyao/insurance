#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.competition import DEFAULT_CASE_PROFILE_PATH, DEFAULT_COMPETITION_DIR, generate_case_profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="生成竞赛案例原文级 profile 缓存")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--output", default=str(DEFAULT_CASE_PROFILE_PATH), help="输出 JSONL 路径")
    args = parser.parse_args()
    result = generate_case_profiles(args.data_dir, args.output)
    print(f"generated {result['count']} profiles -> {result['path']}")


if __name__ == "__main__":
    main()
