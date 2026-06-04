#!/usr/bin/env python3
"""Run ``tune_bsl_xgboost.py`` with final portfolio **top_k=30** unless overridden.

Does not change ``tune_bsl_xgboost.py``.

Example::

    python tune_bsl_xgboost_top30.py --as-of 20260430 --out submissions/tuned30.csv \\
        --features-module features_1_nic_3days --cv-folds 8
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "tune_bsl_xgboost.py"


def _argv_has_top_k(argv: list[str]) -> bool:
    for a in argv:
        if a == "--top-k" or a.startswith("--top-k="):
            return True
    return False


def main() -> None:
    args = list(sys.argv[1:])
    if not _argv_has_top_k(args):
        args = ["--top-k", "30"] + args
    raise SystemExit(subprocess.call([sys.executable, str(TARGET)] + args))


if __name__ == "__main__":
    main()
