"""Deprecated shim: renamed to ``ensemble_locked_xgb_lgb_features_new.py``.

This file forwards ``argv`` to that module so older commands keep working while you migrate URLs
and shells to the clearer name (the ensemble already uses ``features_new`` exclusively).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

def _forward() -> None:
    tgt = Path(__file__).resolve().parent / "ensemble_locked_xgb_lgb_features_new.py"
    subprocess.check_call([sys.executable, str(tgt)] + sys.argv[1:])


if __name__ == "__main__":
    _forward()
