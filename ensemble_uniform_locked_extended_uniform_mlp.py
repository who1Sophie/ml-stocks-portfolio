"""Lock **uniform** ensemble (Method 1) for **xgb + lgb + rf + mlp + lin** on ``feature_1_nicholai_extended``.

- Tree / forest / linear hyperparameters match ``ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py``
  (roll-aligned ``run_*_roll_score`` recipe, ``cv_folds=0`` parity on the four non-MLP members).
- **MLP** hyperparameters match ``ensemble_uniform_locked.py`` (tuned on ``features_1_nicholai`` in that
  workflow — if you tune MLP on extended features, edit the **MLP_*** block below).

Run::

    python ensemble_uniform_locked_extended_uniform_mlp.py

Overrides::

    python ensemble_uniform_locked_extended_uniform_mlp.py --as-of 20260509 \\
        --out submissions/mine.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Submission knobs
# ---------------------------------------------------------------------------
MODELS = "xgb,lgb,rf,mlp,lin"
OUT_PATH = "submissions/ensemble_uniform_nicholai_extended_xgb_lgb_rf_mlp_lin.csv"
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
LIN_HUBER_EPSILON = "1.35"
LIN_RECENCY_HALF_LIFE = 0.0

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

# ---------------------------------------------------------------------------
# MLP — same locked block as ensemble_uniform_locked.py
# ---------------------------------------------------------------------------
MLP_HIDDEN = "128,64"
MLP_ALPHA = 3e-4
MLP_LEARNING_RATE = 0.003
MLP_MAX_ITER = 100
MLP_BATCH_SIZE = 16384
MLP_SCALER = "standard"
MLP_EARLY_STOPPING = False
MLP_TOL = 1e-4
MLP_RANDOM_STATE = 42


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
        "--mlp-features",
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
        "--lin-huber-epsilon",
        LIN_HUBER_EPSILON,
        "--lin-recency-half-life",
        str(LIN_RECENCY_HALF_LIFE),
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
        "--mlp-hidden",
        MLP_HIDDEN,
        "--mlp-alpha",
        str(MLP_ALPHA),
        "--mlp-learning-rate",
        str(MLP_LEARNING_RATE),
        "--mlp-max-iter",
        str(MLP_MAX_ITER),
        "--mlp-batch-size",
        str(MLP_BATCH_SIZE),
        "--mlp-scaler",
        MLP_SCALER,
        "--mlp-tol",
        str(MLP_TOL),
        "--mlp-random-state",
        str(MLP_RANDOM_STATE),
    ]
    argv.extend(_opt_int_kv("--xgb-random-state", XGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-random-state", LGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-max-bin", LGB_MAX_BIN))
    argv.extend(_opt_int_kv("--rf-random-state", RF_RANDOM_STATE))
    if RF_NO_BOOTSTRAP:
        argv.append("--rf-no-bootstrap")
    if MLP_EARLY_STOPPING:
        argv.append("--mlp-early-stopping")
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
