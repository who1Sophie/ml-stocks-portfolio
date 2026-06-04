"""
LightGBM baseline for the CSI500 stock-selection competition.

Pipeline
--------
1. Load data/prices.parquet
2. Build features + 5-day forward target (``--features-module``: default ``features_1``,
   or e.g. ``features``, ``features_orig``)
3. **Optional grid**: comma-separated values on hyperparameter flags, or ``--depth-leaves-grid
   {coarse,full}`` for curated ``(max_depth, num_leaves)`` pairs (mutually exclusive with
   ``--max-depth`` / ``--num-leaves``).
4. **Time-series CV** (default ``--cv-folds 8``): non-overlapping validation blocks at the
   tail of the train pool, each ``VAL_DAYS`` long, separated by ``EMBARGO_DAYS``. Prints
   rank IC per fold and **mean / sample std** across folds. Use ``--cv-folds 0`` to skip.
5. After the grid (or single config), train the **winner** again on the holdout for submission.
6. Predict on the most recent date (or ``--as-of``)
7. Build a portfolio: top-K names, score-weighted with the 10% cap

Usage
-----
  python baseline_lightgbm.py --depth-leaves-grid coarse --random-state 42
  python baseline_lightgbm.py                       # 8-fold CV summary + predict
  python baseline_lightgbm.py --cv-folds 0          # skip CV (faster)
  python baseline_lightgbm.py --as-of 20260503      # predict as of a given date
  python baseline_lightgbm.py --features-module features --as-of 20260503 --out submissions/week1.csv
  python baseline_lightgbm.py --top-k 50 --num-leaves 63 --learning-rate 0.03 --out submission_lgb.csv
  FEATURE_PRESET=doc_suggested python baseline_lightgbm.py
  python baseline_lightgbm.py --features-module features_presets --feature-preset plus_index
  python baseline_lightgbm.py --help                # all flags
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import inspect
import itertools
import os
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from feature_2 import apply_feature_preset_from_argv, list_feature_presets

apply_feature_preset_from_argv()

from features_1 import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    FORWARD_HORIZON,
    prediction_frame,
    training_frame,
)

DATA_DIR = Path(__file__).parent / "data"
FEATURE_PRESET_MODULES = frozenset({"features_presets"})


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    bf = feat.build_features
    if len(inspect.signature(bf).parameters) == 1:
        return bf(prices)
    return bf(prices, index_df)


VAL_DAYS = 10
EMBARGO_DAYS = 5
MIN_STOCKS = 30
MAX_WEIGHT = 0.10
DEFAULT_TOP_K = 50
DEFAULT_CV_FOLDS = 8
MIN_TRAIN_DATES = 20
LOG_ROOT = Path(__file__).parent / "logs"

# Curated (max_depth, num_leaves) pairs with num_leaves <= 2**max_depth - 1 when max_depth >= 0.
DEPTH_LEAVES_GRID_COARSE: tuple[tuple[int, int], ...] = (
    (4, 15),
    (5, 15),
    (5, 31),
    (6, 31),
    (6, 63),
    (7, 63),
    (7, 127),
    (-1, 31),
    (-1, 63),
    (-1, 127),
)
DEPTH_LEAVES_GRID_FULL: tuple[tuple[int, int], ...] = DEPTH_LEAVES_GRID_COARSE + (
    (5, 23),
    (6, 47),
    (7, 95),
    (-1, 95),
)


def _validate_depth_leaves_preset(pairs: tuple[tuple[int, int], ...], *, name: str) -> None:
    for md, nl in pairs:
        if md >= 0:
            cap = (1 << md) - 1
            if nl > cap:
                raise ValueError(
                    f"{name}: pair ({md}, {nl}) violates num_leaves <= 2**max_depth - 1 ({cap})"
                )


_validate_depth_leaves_preset(DEPTH_LEAVES_GRID_COARSE, name="DEPTH_LEAVES_GRID_COARSE")
_validate_depth_leaves_preset(DEPTH_LEAVES_GRID_FULL, name="DEPTH_LEAVES_GRID_FULL")


class _Tee:
    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, s: str) -> int:
        for st in self._streams:
            st.write(s)
        return len(s) if s else 0

    def flush(self) -> None:
        for st in self._streams:
            st.flush()

    @property
    def encoding(self):
        return getattr(self._streams[0], "encoding", "utf-8")


@contextmanager
def _tee_stdio_to_file(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    real_out, real_err = sys.stdout, sys.stderr
    f = open(log_path, "w", encoding="utf-8")
    try:
        sys.stdout = _Tee(real_out, f)
        sys.stderr = _Tee(real_err, f)
        yield
    finally:
        sys.stdout, sys.stderr = real_out, real_err
        f.close()


def _fit_lgbm(
    model: lgb.LGBMRegressor,
    X_train,
    y_train,
    eval_set,
    *,
    early_stopping_rounds: int,
) -> None:
    fit_sig = inspect.signature(model.fit)
    kwargs: dict = {
        "X": X_train,
        "y": y_train,
        "eval_set": eval_set,
    }
    if "callbacks" in fit_sig.parameters:
        kwargs["callbacks"] = [
            lgb.early_stopping(stopping_rounds=early_stopping_rounds),
            lgb.log_evaluation(period=0),
        ]
    else:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    model.fit(**kwargs)


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    subsample: float,
    subsample_freq: int,
    colsample_bytree: float,
    min_child_samples: int,
    min_split_gain: float,
    reg_lambda: float,
    reg_alpha: float,
    max_bin: int | None,
    early_stopping_rounds: int,
    random_state: int | None,
) -> lgb.LGBMRegressor:
    params: dict = {
        "boosting_type": boosting_type,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "subsample_freq": subsample_freq,
        "colsample_bytree": colsample_bytree,
        "min_child_samples": min_child_samples,
        "min_split_gain": min_split_gain,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
        "objective": "regression",
    }
    if max_depth >= 0:
        params["max_depth"] = max_depth
    params["num_leaves"] = num_leaves
    if max_bin is not None:
        params["max_bin"] = max_bin

    model = lgb.LGBMRegressor(**params)
    _fit_lgbm(
        model,
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        [(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])],
        early_stopping_rounds=early_stopping_rounds,
    )
    return model


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else float("nan")


def _cv_fold_ic_std(ics: Sequence[float]) -> float:
    arr = np.asarray(ics, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _ts_cv_fold_bounds(
    n_dates: int,
    fold_index: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[int, int, int]:
    """(val_start_idx, val_end_idx, train_end_idx_exclusive) into sorted ``all_dates``.

    ``fold_index`` 0 is the most recent validation window. Same layout as
    ``tune_bsl_xgboost.py`` / ``baseline_mlp.py``.
    """
    start_i = n_dates - (fold_index + 1) * val_days - fold_index * embargo_days
    end_i = n_dates - fold_index * val_days - fold_index * embargo_days
    train_end_excl = start_i - embargo_days
    return start_i, end_i, train_end_excl


def _min_dates_for_ts_cv(n_folds: int) -> int:
    return n_folds * VAL_DAYS + n_folds * EMBARGO_DAYS + MIN_TRAIN_DATES


def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(all_dates)
    start_i, end_i, train_end_excl = _ts_cv_fold_bounds(
        n, fold_index, val_days=VAL_DAYS, embargo_days=EMBARGO_DAYS
    )
    if start_i < 0 or train_end_excl < MIN_TRAIN_DATES:
        raise RuntimeError(
            f"CV fold {fold_index}: not enough history (n_dates={n}, "
            f"need >= {_min_dates_for_ts_cv(n_folds)})"
        )
    train_dates = all_dates[:train_end_excl]
    val_dates = all_dates[start_i:end_i]
    train_df = train_pool[train_pool["date"].isin(train_dates)]
    val_df = train_pool[train_pool["date"].isin(val_dates)]
    return train_df, val_df


def run_time_series_cv(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    n_folds: int,
    *,
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    subsample: float,
    subsample_freq: int,
    colsample_bytree: float,
    min_child_samples: int,
    min_split_gain: float,
    reg_lambda: float,
    reg_alpha: float,
    max_bin: int | None,
    early_stopping_rounds: int,
    random_state: int | None,
) -> list[float]:
    """Train one model per fold; return rank IC per fold.

    ``fold_index`` 0 (printed as ``CV fold 1``) is the **most recent** validation window.
    """
    need = _min_dates_for_ts_cv(n_folds)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs at least {need} trading days in train_pool "
            f"for {n_folds} folds (got {len(all_dates)}). Use --cv-folds 0 to skip, "
            "or download more history."
        )
    ics: list[float] = []
    for i in range(n_folds):
        tr, va = time_series_cv_split(train_pool, all_dates, i, n_folds)
        model = train_model(
            tr,
            va,
            boosting_type=boosting_type,
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            min_child_samples=min_child_samples,
            min_split_gain=min_split_gain,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            max_bin=max_bin,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )
        pred = model.predict(va[FEATURE_COLUMNS])
        ic = rank_ic(va[TARGET_COLUMN].to_numpy(), pred, va["date"].to_numpy())
        ics.append(ic)
        v0, v1 = va["date"].min().date(), va["date"].max().date()
        print(f"   CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}")
    return ics


def _parse_opt_int_list(raw: str | None, *, default: int) -> list[int]:
    if raw is None or not str(raw).strip():
        return [default]
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_opt_float_list(raw: str | None, *, default: float) -> list[float]:
    if raw is None or not str(raw).strip():
        return [default]
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _trial_is_better(
    m_new: dict[str, float],
    m_best: dict[str, float] | None,
    *,
    use_cv: bool,
) -> bool:
    if m_best is None:
        return True
    if np.isnan(m_new["holdout_ic"]):
        return False
    if use_cv and np.isnan(m_new["cv_mean_ic"]):
        return False
    if use_cv:
        if m_new["cv_mean_ic"] > m_best["cv_mean_ic"] + 1e-12:
            return True
        if (
            abs(m_new["cv_mean_ic"] - m_best["cv_mean_ic"]) <= 1e-12
            and m_new["cv_std_ic"] < m_best["cv_std_ic"] - 1e-12
        ):
            return True
        return False
    return m_new["holdout_ic"] > m_best["holdout_ic"] + 1e-12


def evaluate_hyperparam_set(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cv_folds: int,
    *,
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    subsample: float,
    subsample_freq: int,
    colsample_bytree: float,
    min_child_samples: int,
    min_split_gain: float,
    reg_lambda: float,
    reg_alpha: float,
    max_bin: int | None,
    early_stopping_rounds: int,
    random_state: int | None,
) -> dict[str, float]:
    """Train/eval one hyperparameter tuple: optional K-fold CV, then holdout fit + holdout IC."""
    metrics: dict[str, float] = {}
    if cv_folds >= 2:
        ics = run_time_series_cv(
            train_pool,
            all_dates,
            cv_folds,
            boosting_type=boosting_type,
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=subsample,
            subsample_freq=subsample_freq,
            colsample_bytree=colsample_bytree,
            min_child_samples=min_child_samples,
            min_split_gain=min_split_gain,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            max_bin=max_bin,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )
        metrics["cv_mean_ic"] = float(np.nanmean(np.asarray(ics, dtype=float)))
        metrics["cv_std_ic"] = _cv_fold_ic_std(ics)
        print(
            f"   CV rank IC mean = {metrics['cv_mean_ic']:.4f}, "
            f"std = {metrics['cv_std_ic']:.4f}"
        )
    else:
        metrics["cv_mean_ic"] = float("nan")
        metrics["cv_std_ic"] = float("nan")

    model = train_model(
        train_df,
        val_df,
        boosting_type=boosting_type,
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        subsample=subsample,
        subsample_freq=subsample_freq,
        colsample_bytree=colsample_bytree,
        min_child_samples=min_child_samples,
        min_split_gain=min_split_gain,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        max_bin=max_bin,
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
    )
    pred = model.predict(val_df[FEATURE_COLUMNS])
    metrics["holdout_ic"] = rank_ic(
        val_df[TARGET_COLUMN].to_numpy(), pred, val_df["date"].to_numpy()
    )
    print(f"   holdout rank IC (this trial): {metrics['holdout_ic']:.4f}")
    return metrics


def build_portfolio(scores: pd.Series, top_k: int = DEFAULT_TOP_K) -> pd.Series:
    if top_k < MIN_STOCKS:
        raise ValueError(f"top_k must be >= {MIN_STOCKS} (rule)")
    chosen = scores.sort_values(ascending=False).head(top_k).copy()

    ranks = np.arange(top_k, 0, -1, dtype=float)
    w = pd.Series(ranks / ranks.sum(), index=chosen.index)

    for _ in range(50):
        over = w > MAX_WEIGHT
        if not over.any():
            break
        excess = (w[over] - MAX_WEIGHT).sum()
        w[over] = MAX_WEIGHT
        free = ~over
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()

    assert abs(w.sum() - 1.0) < 1e-6, f"weights sum to {w.sum()}"
    assert (w <= MAX_WEIGHT + 1e-9).all(), "cap violated"
    assert (w > 0).sum() >= MIN_STOCKS, "too few names"
    return w


def main():
    p = argparse.ArgumentParser(
        description=(
            "LightGBM baseline — pass hyperparameters as flags (see --help). "
            "Default --features-module is features_1."
        ),
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument(
        "--index",
        default=str(DATA_DIR / "index.parquet"),
        help="Benchmark bars for index-linked features.",
    )
    p.add_argument(
        "--features-module",
        default="features_1",
        metavar="NAME",
        help=(
            "Importable module with FEATURE_COLUMNS, build_features, training_frame, "
            "prediction_frame (e.g. features_1, features, features_orig)."
        ),
    )
    p.add_argument("--as-of", default=None, help="YYYYMMDD; defaults to latest date in data")
    p.add_argument(
        "--feature-preset",
        choices=list_feature_presets(),
        default=None,
        metavar="NAME",
        help="Feature preset (must apply at process start; place early on argv).",
    )
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out", default="submission_lgb.csv")

    p.add_argument(
        "--boosting-type",
        default="gbdt",
        choices=("gbdt", "dart", "goss", "rf"),
        help="LightGBM boosting type.",
    )
    p.add_argument(
        "--n-estimators",
        type=str,
        default=None,
        metavar="N[,N,...]",
        help="Comma-separated integers (default: 400). Several values → full Cartesian grid with other multi-value flags.",
    )
    p.add_argument(
        "--max-depth",
        type=str,
        default=None,
        metavar="D[,D,...]",
        help=(
            "Comma-separated integers (default: 5). Ignored if --depth-leaves-grid is set. "
            "Use -1 for no depth limit. Include negatives with equals form, e.g. --max-depth=-1,5."
        ),
    )
    p.add_argument(
        "--num-leaves",
        type=str,
        default=None,
        metavar="L[,L,...]",
        help="Comma-separated (default: 31). Ignored if --depth-leaves-grid is set.",
    )
    p.add_argument(
        "--learning-rate",
        type=str,
        default=None,
        metavar="F[,F,...]",
        help="Comma-separated floats (default: 0.05).",
    )
    p.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="Row subsample (bagging) fraction; set to 1.0 to disable.",
    )
    p.add_argument(
        "--subsample-freq",
        type=int,
        default=1,
        help="Bagging frequency; 0 disables bagging. Use 1 with subsample < 1.",
    )
    p.add_argument("--colsample-bytree", type=float, default=0.8)
    p.add_argument(
        "--min-child-samples",
        type=str,
        default=None,
        metavar="M[,M,...]",
        help="Comma-separated (default: 20).",
    )
    p.add_argument(
        "--min-split-gain",
        type=str,
        default=None,
        metavar="G[,G,...]",
        help="Comma-separated floats (default: 0).",
    )
    p.add_argument("--reg-lambda", type=float, default=1.0)
    p.add_argument("--reg-alpha", type=float, default=0.0)
    p.add_argument(
        "--max-bin",
        type=int,
        default=None,
        help="If set, max number of bins for continuous features (LightGBM default otherwise).",
    )
    p.add_argument(
        "--depth-leaves-grid",
        choices=("coarse", "full"),
        default=None,
        metavar="PRESET",
        help=(
            "Sweep only curated (max_depth, num_leaves) pairs (valid vs 2**depth-1). "
            "Mutually exclusive with --max-depth and --num-leaves. "
            "Coarse: 10 pairs; full: 14 pairs; still × comma-grids on other flags."
        ),
    )
    p.add_argument("--early-stopping-rounds", type=int, default=30)
    p.add_argument("--random-state", type=int, default=None)
    p.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        metavar="K",
        help=(
            f"Time-series CV folds on the train_pool tail (default: {DEFAULT_CV_FOLDS}). "
            f"0 = skip CV; 1 = skip (use 0 or >= 2). Each fold uses VAL_DAYS={VAL_DAYS}, "
            f"EMBARGO_DAYS={EMBARGO_DAYS}. Prints per-fold rank IC and mean/std across folds."
        ),
    )
    args = p.parse_args()

    if args.cv_folds < 0:
        p.error("--cv-folds must be >= 0")

    n_est_l = _parse_opt_int_list(args.n_estimators, default=400)
    md_l = _parse_opt_int_list(args.max_depth, default=5)
    nl_l = _parse_opt_int_list(args.num_leaves, default=31)
    lr_l = _parse_opt_float_list(args.learning_rate, default=0.05)
    mcs_l = _parse_opt_int_list(args.min_child_samples, default=20)
    msg_l = _parse_opt_float_list(args.min_split_gain, default=0.0)

    sweep_names = (
        "n_estimators",
        "max_depth",
        "num_leaves",
        "learning_rate",
        "min_child_samples",
        "min_split_gain",
    )
    if args.depth_leaves_grid is not None:
        if args.max_depth is not None or args.num_leaves is not None:
            p.error(
                "When using --depth-leaves-grid, omit --max-depth and --num-leaves "
                "(those pairs come from the preset)."
            )
        pairs = (
            DEPTH_LEAVES_GRID_COARSE
            if args.depth_leaves_grid == "coarse"
            else DEPTH_LEAVES_GRID_FULL
        )
        sweep_product = [
            (ne, md, nl, lr, mcs, msg)
            for md, nl in pairs
            for ne, lr, mcs, msg in itertools.product(n_est_l, lr_l, mcs_l, msg_l)
        ]
    else:
        sweep_product = list(
            itertools.product(n_est_l, md_l, nl_l, lr_l, mcs_l, msg_l)
        )
    n_grid = len(sweep_product)

    if args.feature_preset is not None and args.features_module in FEATURE_PRESET_MODULES:
        env_p = os.environ.get("FEATURE_PRESET", "").strip().lower()
        if env_p != args.feature_preset:
            p.error(
                f"--feature-preset {args.feature_preset!r} did not apply at import "
                f"(FEATURE_PRESET is {env_p or '(unset)'!r}). "
                "Put --feature-preset immediately after ``python baseline_lightgbm.py``."
            )

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    train_log = LOG_ROOT / "tune_train" / f"lgb_{ts}.log"
    eval_log = LOG_ROOT / "tune_eval" / f"lgb_{ts}" / "log"

    with _tee_stdio_to_file(train_log):
        print(f">> baseline_lightgbm.py | logs: train={train_log} eval={eval_log}")
        print(f">> Loading {args.prices}")
        prices = pd.read_parquet(args.prices)
        print(
            f"   {len(prices):,} rows, {prices['stock_code'].nunique()} stocks, "
            f"dates {prices['date'].min().date()} to {prices['date'].max().date()}"
        )
        index_df = pd.read_parquet(args.index)
        print(f">> Loading index {args.index} ({len(index_df):,} rows)")

        global FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON, training_frame, prediction_frame
        try:
            feat = importlib.import_module(args.features_module)
        except ImportError as e:
            raise SystemExit(
                f"Cannot import --features-module {args.features_module!r}: {e}\n"
                "Use a module name without .py (e.g. features_1, features)."
            ) from e
        FEATURE_COLUMNS = list(feat.FEATURE_COLUMNS)
        TARGET_COLUMN = feat.TARGET_COLUMN
        FORWARD_HORIZON = int(feat.FORWARD_HORIZON)
        training_frame = feat.training_frame
        prediction_frame = feat.prediction_frame
        print(f">> Features module: {args.features_module} ({len(FEATURE_COLUMNS)} columns)")

        print(">> Building features")
        panel = _build_feature_panel(feat, prices, index_df)
        as_of_ts = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
        trading_dates = np.sort(panel["date"].unique())
        as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
        cutoff_idx = max(0, as_of_idx - FORWARD_HORIZON)
        train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
        train_pool = training_frame(panel, max_date=train_cutoff)

        all_dates = np.sort(train_pool["date"].unique())
        if len(all_dates) < VAL_DAYS + EMBARGO_DAYS + 20:
            raise RuntimeError("Not enough dates to train; download more history.")
        if args.cv_folds >= 2:
            need_cv = _min_dates_for_ts_cv(args.cv_folds)
            if len(all_dates) < need_cv:
                raise RuntimeError(
                    f"train_pool has {len(all_dates)} trading days; --cv-folds {args.cv_folds} "
                    f"needs at least {need_cv}. Use --cv-folds 0 to skip CV, use fewer folds, "
                    "or download more history."
                )
        val_start = pd.Timestamp(all_dates[-VAL_DAYS])
        train_end = pd.Timestamp(all_dates[-(VAL_DAYS + EMBARGO_DAYS + 1)])
        train_df = train_pool[train_pool["date"] <= train_end]
        val_df = train_pool[train_pool["date"] >= val_start]
        print(f"   train: {len(train_df):,} rows up to {train_end.date()}")
        print(f"   embargo: {EMBARGO_DAYS} trading days (discarded)")
        print(f"   val (holdout): {len(val_df):,} rows from {val_start.date()}")

        if n_grid > 1:
            if args.depth_leaves_grid:
                pn = (
                    len(DEPTH_LEAVES_GRID_COARSE)
                    if args.depth_leaves_grid == "coarse"
                    else len(DEPTH_LEAVES_GRID_FULL)
                )
                print(
                    f">> Hyperparameter grid: "
                    f"{n_grid} trials (--depth-leaves-grid {args.depth_leaves_grid}: "
                    f"{pn} curated (max_depth, num_leaves) pairs × other flag grids)"
                )
            else:
                print(
                    f">> Hyperparameter grid: {n_grid} trials (Cartesian product of "
                    "comma-separated flags)"
                )
        elif args.cv_folds >= 2:
            print(
                f">> Time-series CV ({args.cv_folds} folds, VAL_DAYS={VAL_DAYS}, "
                f"EMBARGO_DAYS={EMBARGO_DAYS})"
            )
        elif args.cv_folds == 1:
            print(">> --cv-folds 1: skipping CV (use 0 or >= 2)")

        use_cv_score = args.cv_folds >= 2
        best_metrics: dict[str, float] | None = None
        best_combo: tuple | None = None
        sweep_rows: list[dict] = []

        for ti, combo in enumerate(sweep_product):
            skw = dict(zip(sweep_names, combo))
            if n_grid > 1:
                print(
                    f"\n>> Grid trial {ti + 1}/{n_grid} "
                    f"n_est={skw['n_estimators']} max_depth={skw['max_depth']} "
                    f"num_leaves={skw['num_leaves']} lr={skw['learning_rate']} "
                    f"min_child_samples={skw['min_child_samples']} "
                    f"min_split_gain={skw['min_split_gain']}"
                )

            metrics = evaluate_hyperparam_set(
                train_pool,
                all_dates,
                train_df,
                val_df,
                args.cv_folds,
                boosting_type=args.boosting_type,
                n_estimators=skw["n_estimators"],
                max_depth=skw["max_depth"],
                num_leaves=skw["num_leaves"],
                learning_rate=skw["learning_rate"],
                subsample=args.subsample,
                subsample_freq=args.subsample_freq,
                colsample_bytree=args.colsample_bytree,
                min_child_samples=skw["min_child_samples"],
                min_split_gain=skw["min_split_gain"],
                reg_lambda=args.reg_lambda,
                reg_alpha=args.reg_alpha,
                max_bin=args.max_bin,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
            )
            sweep_rows.append({**skw, **metrics})
            if _trial_is_better(metrics, best_metrics, use_cv=use_cv_score):
                best_metrics = metrics
                best_combo = combo

        if best_combo is None or best_metrics is None:
            raise RuntimeError("No valid trial (all NaN IC?).")

        if n_grid > 1:
            print("\n>> Sweep summary:")
            res = pd.DataFrame(sweep_rows)
            if use_cv_score:
                res = res.sort_values(
                    by=["cv_mean_ic", "holdout_ic", "cv_std_ic"],
                    ascending=[False, False, True],
                )
            else:
                res = res.sort_values(by=["holdout_ic"], ascending=False)
            show_cols = [
                "n_estimators",
                "max_depth",
                "num_leaves",
                "learning_rate",
                "min_child_samples",
                "min_split_gain",
                "cv_mean_ic",
                "cv_std_ic",
                "holdout_ic",
            ]
            show_cols = [c for c in show_cols if c in res.columns]
            print(res[show_cols].to_string(index=False))
            best_skw = dict(zip(sweep_names, best_combo))
            print("\n>> Best trial:", best_skw)
            if use_cv_score:
                print(
                    f"   selection: highest CV mean IC, tie-break lower CV std "
                    f"(mean={best_metrics['cv_mean_ic']:.4f}, std={best_metrics['cv_std_ic']:.4f}, "
                    f"holdout={best_metrics['holdout_ic']:.4f})"
                )
            else:
                print(f"   selection: highest holdout IC ({best_metrics['holdout_ic']:.4f})")

        best_skw = dict(zip(sweep_names, best_combo))
        print("\n>> Retraining best configuration for submission (--out)")
        model = train_model(
            train_df,
            val_df,
            boosting_type=args.boosting_type,
            n_estimators=best_skw["n_estimators"],
            max_depth=best_skw["max_depth"],
            num_leaves=best_skw["num_leaves"],
            learning_rate=best_skw["learning_rate"],
            subsample=args.subsample,
            subsample_freq=args.subsample_freq,
            colsample_bytree=args.colsample_bytree,
            min_child_samples=best_skw["min_child_samples"],
            min_split_gain=best_skw["min_split_gain"],
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            max_bin=args.max_bin,
            early_stopping_rounds=args.early_stopping_rounds,
            random_state=args.random_state,
        )

    with _tee_stdio_to_file(eval_log):
        val_pred = model.predict(val_df[FEATURE_COLUMNS])
        ic = rank_ic(val_df[TARGET_COLUMN].to_numpy(), val_pred, val_df["date"].to_numpy())
        print(f"   validation rank IC: {ic:.4f}")

        print(">> Predicting portfolio")
        pred_df = prediction_frame(panel, as_of=args.as_of)
        if pred_df.empty:
            raise RuntimeError(f"No rows available for as_of={args.as_of}. Check data.")
        pred_date = pred_df["date"].iloc[0]
        print(f"   as of {pred_date.date()}, scoring {len(pred_df)} stocks")

        pred_df = pred_df.assign(score=model.predict(pred_df[FEATURE_COLUMNS]))
        scores = pred_df.set_index("stock_code")["score"]
        weights = build_portfolio(scores, top_k=args.top_k)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
        out.to_csv(out_path, index=False)
        print(f">> Wrote {len(out)} names to {out_path}")
        print(
            f"   weight summary: min={out['weight'].min():.4f} "
            f"max={out['weight'].max():.4f} sum={out['weight'].sum():.4f}"
        )


if __name__ == "__main__":
    main()
