#!/usr/bin/env python3
"""Run ``baseline_xgboost.py`` with portfolio **top_k=30** unless overridden.

Competition rules require ≥30 names; this picks **exactly** the top 30 by score (then applies
the usual cap/reallocate). Does not modify ``baseline_xgboost.py``.

Example::

    python baseline_xgboost_top30.py --as-of 20260430 --out submissions/sub_top30.csv
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "baseline_xgboost.py"


def _argv_has_top_k(argv: list[str]) -> bool:
    for a in argv:
        if a == "--top-k" or a.startswith("--top-k="):
            return True
    return False


if __name__ == "__main__":
    args = list(sys.argv[1:])
    if not _argv_has_top_k(args):
        args = ["--top-k", "30"] + args
    raise SystemExit(subprocess.call([sys.executable, str(ROOT / "baseline_xgboost.py")] + args))
