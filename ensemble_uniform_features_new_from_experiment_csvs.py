"""Ensemble (Method 1 **uniform** z-score blend) on **`features_new`** for all members.

Hyperparameters are loaded **at runtime** from the latest matching row in each
``docs/*-experiment-runs.csv`` file:

| Member | CSV | Row selection |
|--------|-----|----------------|
| XGB | ``docs/xgboost-experiment-runs.csv`` | Last row whose ``model`` field contains ``features_new`` |
| LGB | ``docs/lgb-experiment-runs.csv`` | Last ``baseline_lightgbm.py`` row with ``features_module == features_new`` |
| RF | ``docs/random-forest-experiment-runs.csv`` | Sole experiment row (**no** ``features_new`` RF row exists; uses listed tuned tree shape) |
| Lin | ``docs/linear-experiment-runs.csv`` | Last row with ``features_module == features_new`` |

**MLP:** ``docs/mlp-experiment-runs.csv`` has no ``features_new`` row yet — this driver uses
``xgb,lgb,rf,lin`` only. When you log an MLP tune on ``features_new``, add a reader branch and append
``mlp`` to ``MODELS``.

Defaults: ``--blend-method uniform``, ``--cv-folds 0``, ``TOP_K`` from the XGB row when present
else **50**.

Run::

    python ensemble_uniform_features_new_from_experiment_csvs.py

Override output / as-of / blend method::

    python ensemble_uniform_features_new_from_experiment_csvs.py --out submissions/ens.csv --as-of 20260430
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"

FEAT = "features_new"
MODELS = "xgb,lgb,rf,lin"
OUT_PATH = "submissions/ensemble_uniform_features_new_from_experiment_csvs.csv"
CV_FOLDS = 0
AS_OF: str | None = None


def _rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(r: dict[str, str], key: str, default: str | None = None) -> str:
    v = (r.get(key) or "").strip()
    if not v and default is not None:
        return default
    return v


def _fint(r: dict[str, str], key: str, default: int | None = None) -> int:
    s = _f(r, key)
    if not s:
        if default is None:
            raise ValueError(f"Missing int field {key!r} in row")
        return default
    return int(float(s))


def _ffloat(r: dict[str, str], key: str, default: float | None = None) -> float:
    s = _f(r, key)
    if not s:
        if default is None:
            raise ValueError(f"Missing float field {key!r} in row")
        return float(default)
    return float(s)


def load_xgb_row() -> dict[str, str]:
    rows = _rows(DOCS / "xgboost-experiment-runs.csv")
    for r in reversed(rows):
        m = _f(r, "model")
        if "features_new" in m:
            return r
    raise ValueError(
        "No xgboost-experiment-runs.csv row with features_new in `model`; "
        "add a row or tune on features_new first."
    )


def load_lgb_row() -> dict[str, str]:
    rows = _rows(DOCS / "lgb-experiment-runs.csv")
    for r in reversed(rows):
        if _f(r, "features_module") == FEAT and "baseline_lightgbm" in _f(r, "script"):
            return r
    raise ValueError(
        "No lgb-experiment-runs.csv baseline_lightgbm row for features_new."
    )


def load_rf_row() -> dict[str, str]:
    rows = _rows(DOCS / "random-forest-experiment-runs.csv")
    data = [r for r in rows if any((r.get(k) or "").strip() for k in r)]
    if not data:
        raise ValueError("random-forest-experiment-runs.csv is empty.")
    return data[-1]


def load_linear_row() -> dict[str, str]:
    rows = _rows(DOCS / "linear-experiment-runs.csv")
    for r in reversed(rows):
        if _f(r, "features_module") == FEAT:
            return r
    raise ValueError("No linear-experiment-runs.csv row with features_module=features_new.")


def build_locked_argv() -> list[str]:
    xgb_r = load_xgb_row()
    lgb_r = load_lgb_row()
    rf_r = load_rf_row()
    lin_r = load_linear_row()

    top_k = _fint(xgb_r, "top_k", 50)

    # XGB (gamma / reg_alpha not in CSV → match baselines)
    xgb_vec = [
        "--xgb-n-estimators",
        str(_fint(xgb_r, "n_estimators")),
        "--xgb-max-depth",
        str(_fint(xgb_r, "max_depth")),
        "--xgb-learning-rate",
        str(_ffloat(xgb_r, "learning_rate")),
        "--xgb-subsample",
        str(_ffloat(xgb_r, "subsample")),
        "--xgb-colsample-bytree",
        str(_ffloat(xgb_r, "colsample_bytree")),
        "--xgb-min-child-weight",
        str(_ffloat(xgb_r, "min_child_weight")),
        "--xgb-reg-lambda",
        str(_ffloat(xgb_r, "reg_lambda")),
        "--xgb-reg-alpha",
        "0.0",
        "--xgb-gamma",
        "0.0",
        "--xgb-early-stopping-rounds",
        str(_fint(xgb_r, "early_stopping_rounds")),
    ]

    # LGB — empty cells → baseline_lightgbm-style defaults
    lgb_vec = [
        "--lgb-boosting-type",
        _f(lgb_r, "boosting_type") or "gbdt",
        "--lgb-n-estimators",
        str(_fint(lgb_r, "n_estimators")),
        "--lgb-max-depth",
        str(_fint(lgb_r, "max_depth")),
        "--lgb-num-leaves",
        str(_fint(lgb_r, "num_leaves")),
        "--lgb-learning-rate",
        str(_ffloat(lgb_r, "learning_rate")),
        "--lgb-subsample",
        str(_ffloat(lgb_r, "subsample", 0.8)),
        "--lgb-subsample-freq",
        "1",
        "--lgb-colsample-bytree",
        str(_ffloat(lgb_r, "colsample_bytree", 0.8)),
        "--lgb-min-child-samples",
        str(_fint(lgb_r, "min_child_samples")),
        "--lgb-min-split-gain",
        str(_ffloat(lgb_r, "min_split_gain", 0.0)),
        "--lgb-reg-lambda",
        str(_ffloat(lgb_r, "reg_lambda", 1.0)),
        "--lgb-reg-alpha",
        str(_ffloat(lgb_r, "reg_alpha", 0.0)),
        "--lgb-early-stopping-rounds",
        str(_fint(lgb_r, "early_stopping_rounds")),
    ]

    rf_vec = [
        "--rf-n-estimators",
        str(_fint(rf_r, "n_estimators")),
        "--rf-max-depth",
        str(_fint(rf_r, "max_depth")),
        "--rf-min-samples-leaf",
        str(_fint(rf_r, "min_samples_leaf")),
        "--rf-min-samples-split",
        str(_fint(rf_r, "min_samples_split", 2)),
        "--rf-max-features",
        _f(rf_r, "max_features") or "sqrt",
        "--rf-max-samples",
        "0.8",
    ]

    lin_vec = [
        "--lin-estimator",
        _f(lin_r, "estimator"),
        "--lin-scaler",
        _f(lin_r, "scaler"),
        "--lin-alphas",
        _f(lin_r, "alpha"),
        "--lin-l1-ratios",
        _f(lin_r, "l1_ratio"),
    ]

    argv: list[str] = [
        "--models",
        MODELS,
        "--blend-method",
        "uniform",
        "--out",
        OUT_PATH,
        "--top-k",
        str(top_k),
        "--cv-folds",
        str(CV_FOLDS),
        "--xgb-features",
        FEAT,
        "--lgb-features",
        FEAT,
        "--rf-features",
        FEAT,
        "--lin-features",
        FEAT,
        *xgb_vec,
        *lgb_vec,
        *rf_vec,
        *lin_vec,
    ]
    if AS_OF is not None:
        argv.extend(["--as-of", AS_OF])
    return argv


if __name__ == "__main__":
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from baseline_ensemble_uniform import build_parser, run_ensemble

    parser = build_parser()
    args = parser.parse_args(build_locked_argv() + sys.argv[1:])
    print(
        f">> ensemble_uniform_features_new_from_experiment_csvs: "
        f"TOP_K={args.top_k}  models={MODELS}  feature module={FEAT}",
        flush=True,
    )
    run_ensemble(args, parser)
