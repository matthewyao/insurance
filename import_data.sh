#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
DATA_PATH="${1:-data/raw}"
python3 scripts/import_data.py "$DATA_PATH" --reset
