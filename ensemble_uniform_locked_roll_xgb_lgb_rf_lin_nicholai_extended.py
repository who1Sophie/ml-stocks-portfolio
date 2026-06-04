"""Lock **uniform** ensemble (Method 1) for **xgb + lgb + rf + lin** on ``feature_1_nicholai_extended``.

Walk-forward **scoring windows** (``as-of`` + ``score_submission`` per window) are defined by
``run_ensemble_uniform_locked_roll_score.py``, not this file. Defaults there: **20** windows,
**5** index sessions per window, **7** sessions between window starts, ``--roll-end 20260430``,
and a **4-session** final window **2026-04-27 → 2026-04-30** (short week before Labour Day in
the index calendar). Use that driver’s ``--window-trading-days``, ``--last-window-trading-days``,
and ``--roll-end`` to change geometry.

Tree / forest hyperparameters mirror the documented ``run_*_roll_score.py`` baselines:

- ``run_xgb_roll_score``: 800 trees, depth 7, lr 0.03, subsample/colsample 0.8,
  ``min_child_weight`` 10, ``reg_lambda`` 1.0, ESR 30, ``top-k`` 30.
- ``run_lgb_roll_score``: 800 est, depth 5, 31 leaves, lr 0.05, ``min_child_samples`` 50, ``top-k`` 30.
- ``run_rf_roll_score``: 600 / 12 / 20 (+ split 2, ``max_features`` sqrt, ``max_samples`` 0.8).

Linear member locks to the **last row** of ``docs/linear-experiment-runs.csv`` (2026-05-09,
``features_1_nicholai_extended``): ElasticNet ``alpha=0.001``, ``l1_ratio=0.5``, ``robust`` scaler.

**Training vs roll:** ``--cv-folds 0`` (default) matches ``--cv-folds 0`` roll subprocess parity; linear row
above used ``cv_folds=8`` for **sweep** only — ensemble still evaluates on **one pooled holdout** like
other members.

Run::

    python ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py

Overrides::

    python ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py --as-of 20260430 \\
        --out submissions/ensemble_trees_lin_roll_hparams.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Submission knobs
# ---------------------------------------------------------------------------
MODELS = "xgb,lgb,rf,lin"
OUT_PATH = "submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv"
TOP_K = 30
CV_FOLDS = 0
AS_OF: str | None = None

FEAT = "feature_1_nicholai_extended"

# ---------------------------------------------------------------------------
# Linear — last row of docs/linear-experiment-runs.csv (2026-05-09, Nicholai extended)
# ---------------------------------------------------------------------------
LIN_ESTIMATOR = "elasticnet"
LIN_SCALER = "robust"
LIN_ALPHA_GRID = "0.001"
LIN_L1_RATIOS = "0.5"

# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
XGB_N_ESTIMATORS = 800
XGB_MAX_DEPTH = 7
XGB_LEARNING_RATE = 0.03
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE_BYTREE = 0.8
XGB_MIN_CHILD_WEIGHT = 10.0
XGB_REG_LAMBDA = 1.0
XGB_REG_ALPHA = 0.0
XGB_GAMMA = 0.0
XGB_EARLY_STOPPING_ROUNDS = 30
XGB_RANDOM_STATE: int | None = None

# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------
LGB_BOOSTING_TYPE = "gbdt"
LGB_N_ESTIMATORS = 800
LGB_MAX_DEPTH = 5
LGB_NUM_LEAVES = 31
LGB_LEARNING_RATE = 0.05
LGB_SUBSAMPLE = 0.8
LGB_SUBSAMPLE_FREQ = 1
LGB_COLSAMPLE_BYTREE = 0.8
LGB_MIN_CHILD_SAMPLES = 50
LGB_MIN_SPLIT_GAIN = 0.0
LGB_REG_LAMBDA = 1.0
LGB_REG_ALPHA = 0.0
LGB_MAX_BIN: int | None = None
LGB_EARLY_STOPPING_ROUNDS = 30
LGB_RANDOM_STATE: int | None = None

# ---------------------------------------------------------------------------
# Random forest
# ---------------------------------------------------------------------------
RF_N_ESTIMATORS = 600
RF_MAX_DEPTH = 12
RF_MIN_SAMPLES_LEAF = 20
RF_MIN_SAMPLES_SPLIT = 2
RF_MAX_FEATURES = "sqrt"
RF_MAX_SAMPLES = 0.8
RF_NO_BOOTSTRAP = False
RF_N_JOBS = -1
RF_RANDOM_STATE: int | None = None


def _opt_int_kv(flag: str, value: int | None) -> list[str]:
    if value is None:
        return []
    return [flag, str(value)]


def locked_argv() -> list[str]:
    argv: list[str] = [
        "--models",
        MODELS,
        "--blend-method",
        "uniform",
        "--out",
        OUT_PATH,
        "--top-k",
        str(TOP_K),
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
        "--lin-estimator",
        LIN_ESTIMATOR,
        "--lin-scaler",
        LIN_SCALER,
        "--lin-alphas",
        LIN_ALPHA_GRID,
        "--lin-l1-ratios",
        LIN_L1_RATIOS,
        "--xgb-n-estimators",
        str(XGB_N_ESTIMATORS),
        "--xgb-max-depth",
        str(XGB_MAX_DEPTH),
        "--xgb-learning-rate",
        str(XGB_LEARNING_RATE),
        "--xgb-subsample",
        str(XGB_SUBSAMPLE),
        "--xgb-colsample-bytree",
        str(XGB_COLSAMPLE_BYTREE),
        "--xgb-min-child-weight",
        str(XGB_MIN_CHILD_WEIGHT),
        "--xgb-reg-lambda",
        str(XGB_REG_LAMBDA),
        "--xgb-reg-alpha",
        str(XGB_REG_ALPHA),
        "--xgb-gamma",
        str(XGB_GAMMA),
        "--xgb-early-stopping-rounds",
        str(XGB_EARLY_STOPPING_ROUNDS),
        "--lgb-boosting-type",
        LGB_BOOSTING_TYPE,
        "--lgb-n-estimators",
        str(LGB_N_ESTIMATORS),
        "--lgb-max-depth",
        str(LGB_MAX_DEPTH),
        "--lgb-num-leaves",
        str(LGB_NUM_LEAVES),
        "--lgb-learning-rate",
        str(LGB_LEARNING_RATE),
        "--lgb-subsample",
        str(LGB_SUBSAMPLE),
        "--lgb-subsample-freq",
        str(LGB_SUBSAMPLE_FREQ),
        "--lgb-colsample-bytree",
        str(LGB_COLSAMPLE_BYTREE),
        "--lgb-min-child-samples",
        str(LGB_MIN_CHILD_SAMPLES),
        "--lgb-min-split-gain",
        str(LGB_MIN_SPLIT_GAIN),
        "--lgb-reg-lambda",
        str(LGB_REG_LAMBDA),
        "--lgb-reg-alpha",
        str(LGB_REG_ALPHA),
        "--lgb-early-stopping-rounds",
        str(LGB_EARLY_STOPPING_ROUNDS),
        "--rf-n-estimators",
        str(RF_N_ESTIMATORS),
        "--rf-max-depth",
        str(RF_MAX_DEPTH),
        "--rf-min-samples-leaf",
        str(RF_MIN_SAMPLES_LEAF),
        "--rf-min-samples-split",
        str(RF_MIN_SAMPLES_SPLIT),
        "--rf-max-features",
        RF_MAX_FEATURES,
        "--rf-max-samples",
        str(RF_MAX_SAMPLES),
        "--rf-n-jobs",
        str(RF_N_JOBS),
    ]
    argv.extend(_opt_int_kv("--xgb-random-state", XGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-random-state", LGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-max-bin", LGB_MAX_BIN))
    argv.extend(_opt_int_kv("--rf-random-state", RF_RANDOM_STATE))
    if RF_NO_BOOTSTRAP:
        argv.append("--rf-no-bootstrap")
    if AS_OF is not None:
        argv.extend(["--as-of", AS_OF])
    return argv


if __name__ == "__main__":
    _root = Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from baseline_ensemble_uniform import build_parser, run_ensemble

    parser = build_parser()
    args = parser.parse_args(locked_argv() + sys.argv[1:])
    run_ensemble(args, parser)
