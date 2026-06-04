"""Lock **xgb + lgb + rf** ensemble (Method‑1 **uniform** blend) on ``features_new``.

Uses ``features_new`` (**Nicholai extended columns + grouped long‑horizon / risk‑shape adds**); active
column groups default via ``FEATURES_NEW_GROUPS`` (see ``features_new.py``). Tree hyperparameters
match **latest** roll / tune rows for this module in ``docs/*-experiment-runs.csv`` where noted.

* **XGB:** 800 trees, depth 7, lr 0.03, subsample/colsample 0.8, ``min_child_weight`` 10,
  ``reg_lambda`` 1.0, ESR 30, ``top-k`` 30.
* **LGB:** 800 est, depth 5, 31 leaves, lr 0.05, ``min_child_samples`` 50, same subsample/colsample
  recipe as the RF+lin ensemble lock.
* **RandomForest:** 400 trees, depth **20**, ``min_samples_leaf`` **20** (``rf_new`` grid on
  ``features_new``; CV mean IC 0.0062 in logged sweep); ``sqrt`` features, ``max_samples`` 0.8,
  train-side holdout only (``cv_folds=0`` ensemble driver — RF fits on train split of holdout).

Portfolio construction obeys **30** names + **10 %** cap, but uses **aggressive** intra‑top‑K weights
(see ``PORTFOLIO_WEIGHT_SCHEME`` below). Switch scheme in this file or CLI after the locked argv.

Run::

    python ensemble_locked_xgb_lgb_features_new.py --as-of 20260430 \\
        --out submissions/ensemble_xgb_lgb_features_new_ranksq.csv

Swap to exponential rank weights::

    python ensemble_locked_xgb_lgb_features_new.py \\
        --portfolio-weight-scheme rank_exp --portfolio-exp-temperature 5 \\
        --out submissions/ensemble_xgb_lgb_features_new_rankexp.csv

Walk-forward (**5‑session windows**, step ``7``, default roll end ``20260430``):: run
``run_ensemble_locked_xgb_lgb_roll_score.py`` (see that file for CLI).

This file replaces the former ``ensemble_locked_xgb_lgb_nicholai_extended.py`` wrapper (same locking,
clearer ``features_new`` name). **RF** was added on top of the original xgb+lgb lock.
"""
from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Submission knobs
# ---------------------------------------------------------------------------
MODELS = "xgb,lgb,rf"
OUT_PATH = "submissions/ensemble_xgb_lgb_rf_features_new_rank_sq.csv"
TOP_K = 30
CV_FOLDS = 0
AS_OF: str | None = None

FEAT = "features_new"

PORTFOLIO_WEIGHT_SCHEME = "rank_squared"  # "rank_exp" | "linear"
PORTFOLIO_EXP_TEMPERATURE = 4.0

# ---------------------------------------------------------------------------
# XGBoost — experiment-runs: run_xgb_roll_score (extended roll hparams)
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
# LightGBM — experiment-runs: run_lgb_roll_score (extended roll hparams)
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
# RandomForest — docs/random-forest-experiment-runs.csv: baseline RF on features_new (rf_new.csv)
# ---------------------------------------------------------------------------
RF_N_ESTIMATORS = 400
RF_MAX_DEPTH = 20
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
    return [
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
        "--portfolio-weight-scheme",
        PORTFOLIO_WEIGHT_SCHEME,
        "--portfolio-exp-temperature",
        str(PORTFOLIO_EXP_TEMPERATURE),
        "--xgb-features",
        FEAT,
        "--lgb-features",
        FEAT,
        "--rf-features",
        FEAT,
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
        str(RF_MAX_FEATURES),
        "--rf-max-samples",
        str(RF_MAX_SAMPLES),
        "--rf-n-jobs",
        str(RF_N_JOBS),
        *([] if not RF_NO_BOOTSTRAP else ["--rf-no-bootstrap"]),
        *_opt_int_kv("--xgb-random-state", XGB_RANDOM_STATE),
        *_opt_int_kv("--lgb-random-state", LGB_RANDOM_STATE),
        *_opt_int_kv("--lgb-max-bin", LGB_MAX_BIN),
        *_opt_int_kv("--rf-random-state", RF_RANDOM_STATE),
        *([] if AS_OF is None else ["--as-of", AS_OF]),
    ]


if __name__ == "__main__":
    _root = Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from baseline_ensemble_uniform import build_parser, run_ensemble

    parser = build_parser()
    args = parser.parse_args(locked_argv() + sys.argv[1:])
    run_ensemble(args, parser)
