"""
Locked ensemble where **XGBoost** matches the 3-day feature tune
(see ``docs/xgboost-experiment-runs.csv``: lr 0.03, depth 5, mcw 10, cap 800,
subsample/colsample 0.8, lambda 1, gamma 0).

All members use ``features_1_nic_3days`` so training horizons align with
that 3-day target. **rf** uses your tuned forest (600 trees, depth 12, ``min_samples_leaf`` 20);
match ``baseline_randomforest`` on subsampling via locked flags below. **lin** is locked to **ElasticNet** + **RobustScaler**, **α=0.01**, **l1_ratio=0.5**
(same as a tuned ``baseline_ridge.py`` row; single combo on the ensemble holdout). LGB / MLP keep the same hyperparameters as
``ensemble_uniform_locked.py`` (retune separately if you want 3d-optimal trees/MLP)::

    python ensemble_uniform_locked_nic3d_xgb_tuned.py

    python ensemble_uniform_locked_nic3d_xgb_tuned.py --blend-method simplex_mse --out submissions/mine.csv

To drop the neural net but keep trees + linear::

    python ensemble_uniform_locked_nic3d_xgb_tuned.py --models xgb,lgb,lin

``features_presets``::

    python --feature-preset plus_index ensemble_uniform_locked_nic3d_xgb_tuned.py

"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Submission / membership
# ---------------------------------------------------------------------------
MODELS = "xgb,lgb,mlp,lin,rf"
OUT_PATH = "submission_ensemble_nic3d_xgb_tuned.csv"
TOP_K = 30
BLEND_METHOD = "uniform"  # uniform | simplex_mse | simplex_ic
CV_FOLDS = 8
AS_OF: str | None = None

# Same module for all models (FORWARD_HORIZON=3).
XGB_FEATURES = "features_1_nic_3days"
LGB_FEATURES = "features_1_nic_3days"
MLP_FEATURES = "features_1_nic_3days"
LIN_FEATURES = "features_1_nic_3days"
RF_FEATURES = "features_1_nic_3days"

# ---------------------------------------------------------------------------
# RandomForest — tuned (CV mean IC selection; matches docs/random-forest-experiment-runs.csv)
# ---------------------------------------------------------------------------
RF_N_ESTIMATORS = 600
RF_MAX_DEPTH = 12
RF_MIN_SAMPLES_LEAF = 20
RF_MIN_SAMPLES_SPLIT = 2
RF_MAX_FEATURES = "sqrt"
RF_MAX_SAMPLES = 0.8
RF_N_JOBS = -1
RF_RANDOM_STATE: int | None = None

# ---------------------------------------------------------------------------
# Linear — locked to match baseline_ridge: elasticnet, robust, α=0.01, l1=0.5
# (ensemble CV_FOLDS=8 below; lin still fits this single grid point on the final holdout)
# ---------------------------------------------------------------------------
LIN_ESTIMATOR = "elasticnet"
LIN_SCALER = "robust"
LIN_ALPHAS = "0.001"
LIN_L1_RATIOS = "0.5"
LIN_HUBER_EPSILON = "1.35"
LIN_RECENCY_HALF_LIFE = 0.0

# ---------------------------------------------------------------------------
# XGBoost — 3-day tune (Nicholai sweep)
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
# LightGBM — same locked block as ensemble_uniform_locked.py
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
LGB_EARLY_STOPPING_ROUNDS = 40
LGB_RANDOM_STATE: int | None = None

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
        BLEND_METHOD,
        "--out",
        OUT_PATH,
        "--top-k",
        str(TOP_K),
        "--cv-folds",
        str(CV_FOLDS),
        "--xgb-features",
        XGB_FEATURES,
        "--lgb-features",
        LGB_FEATURES,
        "--mlp-features",
        MLP_FEATURES,
        "--lin-features",
        LIN_FEATURES,
        "--lin-estimator",
        LIN_ESTIMATOR,
        "--lin-scaler",
        LIN_SCALER,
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
        "--rf-features",
        RF_FEATURES,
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
    if LIN_ALPHAS is not None:
        argv.extend(["--lin-alphas", LIN_ALPHAS])
    argv.extend(
        [
            "--lin-l1-ratios",
            LIN_L1_RATIOS,
            "--lin-huber-epsilon",
            LIN_HUBER_EPSILON,
            "--lin-recency-half-life",
            str(LIN_RECENCY_HALF_LIFE),
        ]
    )
    argv.extend(_opt_int_kv("--xgb-random-state", XGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-random-state", LGB_RANDOM_STATE))
    argv.extend(_opt_int_kv("--lgb-max-bin", LGB_MAX_BIN))
    argv.extend(_opt_int_kv("--rf-random-state", RF_RANDOM_STATE))
    if AS_OF is not None:
        argv.extend(["--as-of", AS_OF])
    if MLP_EARLY_STOPPING:
        argv.append("--mlp-early-stopping")
    return argv


if __name__ == "__main__":
    _root = Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from baseline_ensemble_uniform import build_parser, run_ensemble

    parser = build_parser()
    args = parser.parse_args(locked_argv() + sys.argv[1:])
    run_ensemble(args, parser)
