#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

BASELINE="baseline_xgboost.py"

run() {
  echo ">>> python $BASELINE $*"
  python "$BASELINE" "$@"
}


run --out submissions/exp01_baseline.csv 