#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.competition import DEFAULT_COMPETITION_DIR, evaluate_sealed_test_set


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结版本后的测试集聚合评估，不输出逐题明细")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--top-k", type=int, default=5, help="主评估 top_k，内部仍会计算 @10")
    parser.add_argument("--output", default="", help="输出 JSON 路径，默认写入 outputs/sealed_test_evaluation_latest.json")
    args = parser.parse_args()
    result = evaluate_sealed_test_set(
        data_dir=args.data_dir,
        top_k=args.top_k,
        output_path=args.output or None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
