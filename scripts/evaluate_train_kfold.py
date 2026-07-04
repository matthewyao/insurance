#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.competition import DEFAULT_COMPETITION_DIR, OUTPUT_DIR, evaluate_training_set


def main() -> None:
    parser = argparse.ArgumentParser(description="训练集K折泛化代理评估")
    parser.add_argument("--data-dir", default=str(DEFAULT_COMPETITION_DIR), help="竞赛配套数据目录")
    parser.add_argument("--top-k", type=int, default=5, help="主评估 top_k，内部仍会计算 @10")
    parser.add_argument("--output", default="", help="可选输出 JSON 路径")
    args = parser.parse_args()
    result = evaluate_training_set(data_dir=args.data_dir, top_k=args.top_k, dataset="train_kfold")
    if args.output:
        out = Path(args.output).expanduser()
        if not out.is_absolute():
            out = ROOT_DIR / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        default_path = OUTPUT_DIR / "competition_train_kfold_latest.json"
        default_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"dataset": result["dataset"], "metrics": result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
