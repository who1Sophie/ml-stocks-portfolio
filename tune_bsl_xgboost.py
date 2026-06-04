"""
Tunable XGBoost baseline (CSI500 competition).

Pipeline
--------
1. Load data/prices.parquet
2. Build features + 5-day forward target (``--features-module``: default ``features``, or e.g. ``features_orig``)
3. Time-series CV over validation windows at the tail of the train pool (default ``--cv-folds`` 8)
4. Optional: `--tune-lr` grid over `learning_rate` with a high `n_estimators` cap and
   early stopping (mean CV rank IC picks the rate; final fit uses the winner)
5. Optional: `--tune-max-depth` grid (see `docs/2026-04-26_153040_xgboost-hyperparameter-tuning.md`);
   runs after `--tune-lr` when both are set, using the chosen learning rate
6. Optional: `--tune-min-child-weight` grid; runs after `--tune-max-depth` when both set
7. Optional: `--tune-subsample` then `--tune-colsample-bytree` (row / column subsampling grids)
8. Optional: `--tune-reg-lambda` then `--tune-gamma` (regularization / min split gain)
9. Train final XGBoost on the single holdout split (last VAL_DAYS + embargo) for submission
10. Predict and build a rule-compliant portfolio

With ``--tune-*`` and ``--cv-folds`` ≥ 2, each grid trial is scored by **mean** rank IC across
folds; if several trials are within ``--mean-ic-tie-tol`` of the best mean, the one with **lower
sample std** (ddof=1) of fold ICs wins. With ``--cv-folds 0``, tuning uses a single holdout only.

Usage
-----
  python tune_bsl_xgboost.py --out submissions/exp.csv
  python tune_bsl_xgboost.py --tune-lr --n-estimators-max 800 \\
      --learning-rates 0.02,0.03,0.05,0.08 --out submissions/tuned.csv
  # Multiline: every continued line must end with \\ (zsh/bash); missing \\ splits the command.
  python tune_bsl_xgboost.py --tune-lr \\
      --n-estimators-max 800 \\
      --learning-rates 0.02,0.03,0.05,0.08 \\
      --out submissions/tuned.csv
  python tune_bsl_xgboost.py --tune-max-depth --n-estimators-max 800 \\
      --max-depths 3,4,5,6,7 --out submissions/tuned_depth.csv
  python tune_bsl_xgboost.py --tune-lr --tune-max-depth \\
      --n-estimators-max 800 --out submissions/tuned_lr_depth.csv
  python tune_bsl_xgboost.py --tune-min-child-weight --learning-rate 0.05 --max-depth 3 \\
      --n-estimators 800 --min-child-weights 1,5,10,15,20,30 --out submissions/tuned_mcw.csv
  python tune_bsl_xgboost.py --tune-subsample --tune-colsample-bytree \\
      --n-estimators 800 --subsamples 0.6,0.7,0.8,0.9,1.0 \\
      --colsample-bytree-values 0.6,0.7,0.8,0.9,1.0 --out submissions/tuned_sample.csv
  python tune_bsl_xgboost.py --tune-reg-lambda --tune-gamma --n-estimators 800 \\
      --reg-lambdas 0.5,1,2,5 --gammas 0,0.05,0.1,0.2 --mean-ic-tie-tol 0.005 \\
      --out submissions/tuned_reg.csv
  python tune_bsl_xgboost.py --features-module features_orig --tune-lr --n-estimators-max 800 \\
      --learning-rates 0.02,0.03,0.05,0.08 --out submissions/tuned_orig.csv
  python tune_bsl_xgboost.py --cv-folds 0 --tune-lr   # tune on single val window only
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import inspect
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from feature_2 import apply_feature_preset_from_argv, list_feature_presets

apply_feature_preset_from_argv()

from features import (
    FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON,
    training_frame, prediction_frame,
)

DATA_DIR = Path(__file__).parent / "data"
VAL_DAYS = 10               # number of trading days in the validation window
EMBARGO_DAYS = 5            # gap between train end and val start (>= FORWARD_HORIZON
                            # so training targets don't reach into val dates)
MIN_STOCKS = 30             # rule: portfolio must hold >= 30 names
MAX_WEIGHT = 0.10           # rule: per-stock weight cap
DEFAULT_TOP_K = 50          # baseline picks top-50 by predicted score
DEFAULT_CV_FOLDS = 8        # 0 = skip CV; >=2 runs overlapping-free ts-CV at pool tail
MIN_TRAIN_DATES = 20      # minimum unique trading days required in the train slice of a fold
LOG_ROOT = Path(__file__).parent / "logs"
FEATURE_PRESET_MODULES = frozenset({"features_presets"})


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    bf = feat.build_features
    if len(inspect.signature(bf).parameters) == 1:
        return bf(prices)
    return bf(prices, index_df)


def _cv_fold_ic_std(ics: Sequence[float]) -> float:
    """Sample std of per-fold rank IC (ddof=1); 0 when there is only one fold."""
    arr = np.asarray(ics, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _select_best_mean_then_lower_std(
    stats: Mapping[Any, tuple[float, float]],
    *,
    mean_ic_close_tol: float,
) -> tuple[Any, float, float]:
    """Maximize mean CV rank IC; among trials within `mean_ic_close_tol` of the best mean, pick lowest std.

    Each value is (mean_ic, std_ic). Use std_ic=0 when only a single holdout is available.
    """
    items = [(k, m, s) for k, (m, s) in stats.items()]
    best_mean = max(m for _, m, _ in items)
    close = [(k, m, s) for k, m, s in items if m >= best_mean - mean_ic_close_tol]
    close.sort(key=lambda t: (t[2], -t[1]))
    k, m, s = close[0]
    return k, m, s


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
    """Context manager: duplicate stdout+stderr to log_path; restore on exit."""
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


def _ts_cv_fold_bounds(
    n_dates: int,
    fold_index: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[int, int, int]:
    """Return (val_start_idx, val_end_idx, train_end_idx_exclusive) into sorted `all_dates`.

    `fold_index` 0 is the most recent validation window (at the end of the series).
    Training uses all_dates[:train_end_idx_exclusive]. Validation uses
    all_dates[val_start_idx:val_end_idx]. Indices between train_end and val_start are
    the embargo gap (discarded).
    """
    # val_i: [n - (i+1)*L - i*E, n - i*L - i*E)  for i = fold_index
    start_i = n_dates - (fold_index + 1) * val_days - fold_index * embargo_days
    end_i = n_dates - fold_index * val_days - fold_index * embargo_days
    train_end_excl = start_i - embargo_days
    return start_i, end_i, train_end_excl


def _min_dates_for_ts_cv(n_folds: int) -> int:
    """Minimum len(all_dates) so the oldest fold has a non-empty train region."""
    return n_folds * VAL_DAYS + n_folds * EMBARGO_DAYS + MIN_TRAIN_DATES


def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One CV fold: train / embargo / val, same geometry as the single baseline split."""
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
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    gamma: float,
    early_stopping_rounds: int,
    random_state: int | None,
) -> list[float]:
    """Train/evaluate `n_folds` models; return rank IC per fold (fold 0 = most recent val)."""
    ics: list[float] = []
    need = _min_dates_for_ts_cv(n_folds)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs at least {need} trading days in train_pool "
            f"for {n_folds} folds (got {len(all_dates)})."
        )
    for i in range(n_folds):
        tr, va = time_series_cv_split(train_pool, all_dates, i, n_folds)
        model = train_model(
            tr,
            va,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            gamma=gamma,
            early_stopping_rounds=early_stopping_rounds,
            random_state=random_state,
        )
        pred = model.predict(va[FEATURE_COLUMNS])
        ic = rank_ic(va[TARGET_COLUMN].to_numpy(), pred, va["date"].to_numpy())
        ics.append(ic)
        v0, v1 = va["date"].min().date(), va["date"].max().date()
        print(f"   CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}")
    return ics


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    n_estimators: int = 400,
    learning_rate: float = 0.05,
    max_depth: int = 5,
    min_child_weight: float = 10.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
    early_stopping_rounds: int = 30,
    random_state: int | None = None,
) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        gamma=gamma,
        tree_method="hist",
        n_jobs=-1,
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
    )
    model.fit(
        train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN],
        eval_set=[(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])],
        verbose=False,
    )
    return model


def _parse_learning_rates(s: str) -> list[float]:
    out: list[float] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    if not out:
        raise ValueError("empty --learning-rates")
    return out


def tune_learning_rate(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    learning_rates: list[float],
    n_estimators_max: int,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick learning_rate by mean rank IC (CV if cv_folds>=2 else single holdout val)."""
    stats: dict[float, tuple[float, float]] = {}
    for lr in learning_rates:
        print(f">> Tuning trial: learning_rate={lr:g}, n_estimators_cap={n_estimators_max}, "
              f"max_depth={max_depth}, min_child_weight={min_child_weight:g}, "
              f"subsample={subsample:g}, colsample_bytree={colsample_bytree:g}, "
              f"reg_lambda={reg_lambda:g}, gamma={gamma:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators_max,
                learning_rate=lr,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators_max,
                learning_rate=lr,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[lr] = (mean_ic, std_ic)

    best_lr, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected learning_rate={best_lr:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_lr, stats


def _parse_float_list(s: str) -> list[float]:
    out: list[float] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    if not out:
        raise ValueError("empty float list")
    return out


def _parse_int_list(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part, 10))
    if not out:
        raise ValueError("empty int list")
    return out


def tune_max_depth(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_depths: list[int],
    n_estimators: int,
    learning_rate: float,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[int, dict[int, tuple[float, float]]]:
    """Pick max_depth by mean rank IC (CV if cv_folds>=2 else single holdout val)."""
    stats: dict[int, tuple[float, float]] = {}
    for depth in max_depths:
        print(f">> Tuning trial: max_depth={depth}, learning_rate={learning_rate:g}, "
              f"n_estimators_cap={n_estimators}, min_child_weight={min_child_weight:g}, "
              f"subsample={subsample:g}, colsample_bytree={colsample_bytree:g}, "
              f"reg_lambda={reg_lambda:g}, gamma={gamma:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[depth] = (mean_ic, std_ic)

    best_depth, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected max_depth={best_depth} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_depth, stats


def tune_min_child_weight(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    min_child_weights: list[float],
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick min_child_weight by mean rank IC (CV if cv_folds>=2 else single holdout val)."""
    stats: dict[float, tuple[float, float]] = {}
    for mcw in min_child_weights:
        print(f">> Tuning trial: min_child_weight={mcw:g}, max_depth={max_depth}, "
              f"learning_rate={learning_rate:g}, n_estimators_cap={n_estimators}, "
              f"subsample={subsample:g}, colsample_bytree={colsample_bytree:g}, "
              f"reg_lambda={reg_lambda:g}, gamma={gamma:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=mcw,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=mcw,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[mcw] = (mean_ic, std_ic)

    best_mcw, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected min_child_weight={best_mcw:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_mcw, stats


def tune_subsample(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    subsamples: list[float],
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    colsample_bytree: float,
    reg_lambda: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick subsample by mean rank IC; colsample_bytree held fixed."""
    stats: dict[float, tuple[float, float]] = {}
    for sub in subsamples:
        print(f">> Tuning trial: subsample={sub:g}, colsample_bytree={colsample_bytree:g}, "
              f"max_depth={max_depth}, lr={learning_rate:g}, mcw={min_child_weight:g}, "
              f"n_estimators_cap={n_estimators}, reg_lambda={reg_lambda:g}, gamma={gamma:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=sub,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=sub,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[sub] = (mean_ic, std_ic)

    best_sub, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected subsample={best_sub:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_sub, stats


def tune_colsample_bytree(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    colsample_bytrees: list[float],
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    reg_lambda: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick colsample_bytree by mean rank IC; subsample held fixed."""
    stats: dict[float, tuple[float, float]] = {}
    for ctb in colsample_bytrees:
        print(f">> Tuning trial: colsample_bytree={ctb:g}, subsample={subsample:g}, "
              f"max_depth={max_depth}, lr={learning_rate:g}, mcw={min_child_weight:g}, "
              f"n_estimators_cap={n_estimators}, reg_lambda={reg_lambda:g}, gamma={gamma:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=ctb,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=ctb,
                reg_lambda=reg_lambda,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[ctb] = (mean_ic, std_ic)

    best_ctb, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected colsample_bytree={best_ctb:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_ctb, stats


def tune_reg_lambda(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    reg_lambdas: list[float],
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    gamma: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick reg_lambda (L2); gamma held fixed."""
    stats: dict[float, tuple[float, float]] = {}
    for rl in reg_lambdas:
        print(f">> Tuning trial: reg_lambda={rl:g}, gamma={gamma:g}, "
              f"depth={max_depth} lr={learning_rate:g} mcw={min_child_weight:g} "
              f"sub={subsample:g} ctb={colsample_bytree:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=rl,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=rl,
                gamma=gamma,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[rl] = (mean_ic, std_ic)

    best_rl, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected reg_lambda={best_rl:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_rl, stats


def tune_gamma(
    *,
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    gammas: list[float],
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: float,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    cv_folds: int,
    early_stopping_rounds: int,
    random_state: int | None,
    mean_ic_close_tol: float,
) -> tuple[float, dict[float, tuple[float, float]]]:
    """Pick gamma (min split gain); reg_lambda held fixed."""
    stats: dict[float, tuple[float, float]] = {}
    for g in gammas:
        print(f">> Tuning trial: gamma={g:g}, reg_lambda={reg_lambda:g}, "
              f"depth={max_depth} lr={learning_rate:g} mcw={min_child_weight:g}")
        if cv_folds >= 2:
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                cv_folds,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=g,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            mean_ic = float(np.mean(ics))
            std_ic = _cv_fold_ic_std(ics)
            print(f"   mean CV rank IC = {mean_ic:.4f} (std {std_ic:.4f})")
        else:
            model = train_model(
                train_df,
                val_df,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_lambda=reg_lambda,
                gamma=g,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            pred = model.predict(val_df[FEATURE_COLUMNS])
            mean_ic = rank_ic(
                val_df[TARGET_COLUMN].to_numpy(),
                pred,
                val_df["date"].to_numpy(),
            )
            std_ic = 0.0
            print(f"   holdout val rank IC = {mean_ic:.4f} (single window — noisy)")
        stats[g] = (mean_ic, std_ic)

    best_g, bm, bs = _select_best_mean_then_lower_std(
        stats, mean_ic_close_tol=mean_ic_close_tol,
    )
    print(f">> Selected gamma={best_g:g} (mean IC={bm:.4f}, std={bs:.4f}; "
          f"tie_tol={mean_ic_close_tol:g})")
    return best_g, stats


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    """Daily cross-sectional Spearman correlation, averaged over dates."""
    ics = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(rho)
    return float(np.mean(ics)) if ics else float("nan")


def build_portfolio(scores: pd.Series, top_k: int = DEFAULT_TOP_K) -> pd.Series:
    """Top-K names, weight proportional to (rank) then capped at MAX_WEIGHT.

    We use rank-weights rather than score-weights so pathological score scales
    do not produce a single dominant name.  After capping at 10% we redistribute
    spillover to uncapped names and iterate until feasible.
    """
    if top_k < MIN_STOCKS:
        raise ValueError(f"top_k must be >= {MIN_STOCKS} (rule)")
    chosen = scores.sort_values(ascending=False).head(top_k).copy()

    # Rank-based weights (best stock gets largest weight, then normalize).
    ranks = np.arange(top_k, 0, -1, dtype=float)
    w = pd.Series(ranks / ranks.sum(), index=chosen.index)

    # Iteratively cap at MAX_WEIGHT and redistribute to uncapped names.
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
    p = argparse.ArgumentParser()
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument(
        "--index",
        default=str(DATA_DIR / "index.parquet"),
        help="Benchmark bars for index-linked features.",
    )
    p.add_argument(
        "--features-module",
        default="features",
        metavar="NAME",
        help=(
            "Importable module with FEATURE_COLUMNS, build_features, training_frame, "
            "prediction_frame (e.g. features, features_orig). "
            "Use features_orig for the small original column set (prices-only build_features)."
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
    p.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help="Time-series CV folds at the tail of train_pool (default: %(default)s; 0 = skip). "
        "Each fold uses "
        f"{VAL_DAYS} val days and {EMBARGO_DAYS}-day embargo. With --tune-*, each grid point "
        "is scored by mean rank IC across folds; ties within --mean-ic-tie-tol prefer lower "
        "std (sample std, ddof=1). Final model still trains on the single last holdout split.",
    )
    p.add_argument("--out", default="submission.csv")
    p.add_argument(
        "--n-estimators",
        type=int,
        default=400,
        help="Tree cap (use a large value with early stopping; ignored for final fit when --tune-lr).",
    )
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument(
        "--n-estimators-max",
        type=int,
        default=800,
        help="With --tune-lr: upper cap on boosting rounds for every trial and for the final model.",
    )
    p.add_argument(
        "--tune-lr",
        action="store_true",
        help="Grid-search learning_rate (see --learning-rates); selection uses --mean-ic-tie-tol vs CV std.",
    )
    p.add_argument(
        "--learning-rates",
        type=str,
        default="0.02,0.03,0.05,0.08",
        help="Comma-separated list used when --tune-lr is set.",
    )
    p.add_argument("--early-stopping-rounds", type=int, default=30)
    p.add_argument("--random-state", type=int, default=None)
    p.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="Tree depth when not tuning depth; also fixed during --tune-lr before --tune-max-depth.",
    )
    p.add_argument(
        "--tune-max-depth",
        action="store_true",
        help="Grid-search max_depth (see --max-depths); run after --tune-lr if both set.",
    )
    p.add_argument(
        "--max-depths",
        type=str,
        default="3,4,5,6,7",
        help="Comma-separated ints for max_depth when --tune-max-depth (doc suggests 3–8).",
    )
    p.add_argument(
        "--min-child-weight",
        type=float,
        default=10.0,
        help="Fixed when not tuning mcw; also fixed during --tune-lr / --tune-max-depth.",
    )
    p.add_argument(
        "--tune-min-child-weight",
        action="store_true",
        help="Grid-search min_child_weight (see --min-child-weights); after --tune-max-depth if both set.",
    )
    p.add_argument(
        "--min-child-weights",
        type=str,
        default="1,5,10,15,20,30",
        help="Comma-separated floats for min_child_weight when --tune-min-child-weight.",
    )
    p.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="Row subsample when not tuning it; fixed during earlier tune stages.",
    )
    p.add_argument(
        "--colsample-bytree",
        type=float,
        default=0.8,
        help="Column subsample per tree when not tuning it; fixed during --tune-subsample.",
    )
    p.add_argument(
        "--tune-subsample",
        action="store_true",
        help="Grid-search subsample (see --subsamples); after --tune-min-child-weight if both set.",
    )
    p.add_argument(
        "--subsamples",
        type=str,
        default="0.6,0.7,0.8,0.9,1.0",
        help="Comma-separated floats in (0,1] for subsample when --tune-subsample.",
    )
    p.add_argument(
        "--tune-colsample-bytree",
        action="store_true",
        help="Grid-search colsample_bytree (see --colsample-bytree-values); after --tune-subsample.",
    )
    p.add_argument(
        "--colsample-bytree-values",
        type=str,
        default="0.6,0.7,0.8,0.9,1.0",
        help="Comma-separated floats in (0,1] for colsample_bytree when --tune-colsample-bytree.",
    )
    p.add_argument(
        "--reg-lambda",
        type=float,
        default=1.0,
        help="L2 regularization when not tuning it; fixed until --tune-reg-lambda runs.",
    )
    p.add_argument(
        "--gamma",
        type=float,
        default=0.0,
        help="Min split gain when not tuning it; fixed until --tune-gamma runs.",
    )
    p.add_argument(
        "--tune-reg-lambda",
        action="store_true",
        help="Grid-search reg_lambda (see --reg-lambdas); after colsample stage if both set.",
    )
    p.add_argument(
        "--reg-lambdas",
        type=str,
        default="0.5,1,2,5",
        help="Comma-separated floats for reg_lambda when --tune-reg-lambda.",
    )
    p.add_argument(
        "--tune-gamma",
        action="store_true",
        help="Grid-search gamma (see --gammas); after --tune-reg-lambda if both set.",
    )
    p.add_argument(
        "--gammas",
        type=str,
        default="0,0.05,0.1,0.2",
        help="Comma-separated floats for gamma when --tune-gamma.",
    )
    p.add_argument(
        "--mean-ic-tie-tol",
        type=float,
        default=0.005,
        help="When max mean IC minus trial mean IC is <= this, prefer lower CV std (cv-folds>=2).",
    )
    args = p.parse_args()
    _fm = args.features_module.strip()
    if _fm.endswith(".py"):
        _fm = _fm[:-3]
    args.features_module = _fm

    if args.feature_preset is not None and args.features_module in FEATURE_PRESET_MODULES:
        env_p = os.environ.get("FEATURE_PRESET", "").strip().lower()
        if env_p != args.feature_preset:
            p.error(
                f"--feature-preset {args.feature_preset!r} did not apply at import "
                f"(FEATURE_PRESET is {env_p or '(unset)'!r}). "
                "Put --feature-preset immediately after ``python tune_bsl_xgboost.py``."
            )

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    train_log = LOG_ROOT / "train" / f"{ts}.log"
    eval_log = LOG_ROOT / "eval" / ts / "log"

    with _tee_stdio_to_file(train_log):
        print(f">> Loading {args.prices}")
        prices = pd.read_parquet(args.prices)
        print(f"   {len(prices):,} rows, {prices['stock_code'].nunique()} stocks, "
              f"dates {prices['date'].min().date()} to {prices['date'].max().date()}")
        index_df = pd.read_parquet(args.index)
        print(f">> Loading index {args.index} ({len(index_df):,} rows)")

        global FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON, training_frame, prediction_frame
        try:
            feat = importlib.import_module(args.features_module)
        except ImportError as e:
            raise SystemExit(
                f"Cannot import --features-module {args.features_module!r}: {e}\n"
                "Use a module name without .py (e.g. features, features_orig)."
            ) from e
        FEATURE_COLUMNS = list(feat.FEATURE_COLUMNS)
        TARGET_COLUMN = feat.TARGET_COLUMN
        FORWARD_HORIZON = int(feat.FORWARD_HORIZON)
        training_frame = feat.training_frame
        prediction_frame = feat.prediction_frame
        print(f">> Features module: {args.features_module} ({len(FEATURE_COLUMNS)} columns)")

        print(">> Building features")
        panel = _build_feature_panel(feat, prices, index_df)
        # Bound training data so backtesting with --as-of doesn't leak future rows.
        # Training uses features from date t with target = close(t+FORWARD_HORIZON),
        # so we cap training dates at as_of - FORWARD_HORIZON trading days.
        as_of_ts = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
        trading_dates = np.sort(panel["date"].unique())
        as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
        cutoff_idx = max(0, as_of_idx - FORWARD_HORIZON)
        train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
        train_pool = training_frame(panel, max_date=train_cutoff)

        # Time-based split with embargo:
        #   [ ... train ... | embargo (discarded) | val (last VAL_DAYS) ]
        # The embargo prevents training labels (5-day forward) from reaching into
        # dates whose prices also feed the validation features.
        all_dates = np.sort(train_pool["date"].unique())
        if len(all_dates) < VAL_DAYS + EMBARGO_DAYS + MIN_TRAIN_DATES:
            raise RuntimeError("Not enough dates to train; download more history.")

        val_start = pd.Timestamp(all_dates[-VAL_DAYS])
        train_end = pd.Timestamp(all_dates[-(VAL_DAYS + EMBARGO_DAYS + 1)])
        train_df = train_pool[train_pool["date"] <= train_end]
        val_df = train_pool[train_pool["date"] >= val_start]
        print(f"   train: {len(train_df):,} rows up to {train_end.date()}")
        print(f"   embargo: {EMBARGO_DAYS} trading days (discarded)")
        print(f"   val:   {len(val_df):,} rows from {val_start.date()}")

        final_n_estimators = args.n_estimators
        final_learning_rate = args.learning_rate
        final_max_depth = args.max_depth
        final_min_child_weight = args.min_child_weight
        final_subsample = args.subsample
        final_colsample_bytree = args.colsample_bytree
        final_reg_lambda = args.reg_lambda
        final_gamma = args.gamma

        if args.tune_lr:
            lr_grid = _parse_learning_rates(args.learning_rates)
            final_learning_rate, _ = tune_learning_rate(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                learning_rates=lr_grid,
                n_estimators_max=args.n_estimators_max,
                max_depth=args.max_depth,
                min_child_weight=args.min_child_weight,
                subsample=args.subsample,
                colsample_bytree=args.colsample_bytree,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )
            final_n_estimators = args.n_estimators_max
        elif args.cv_folds >= 2:
            print(f">> Time-series CV ({args.cv_folds} folds) — reporting only")
            ics = run_time_series_cv(
                train_pool,
                all_dates,
                args.cv_folds,
                n_estimators=args.n_estimators,
                learning_rate=args.learning_rate,
                max_depth=args.max_depth,
                min_child_weight=args.min_child_weight,
                subsample=args.subsample,
                colsample_bytree=args.colsample_bytree,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
            )
            print(
                f"   CV rank IC mean = {float(np.mean(ics)):.4f}, "
                f"std = {_cv_fold_ic_std(ics):.4f}"
            )
        elif args.cv_folds == 1:
            print(">> --cv-folds 1: skipping CV (use >=2 folds or 0)")

        if args.tune_max_depth:
            depth_grid = _parse_int_list(args.max_depths)
            final_max_depth, _ = tune_max_depth(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                max_depths=depth_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                min_child_weight=final_min_child_weight,
                subsample=final_subsample,
                colsample_bytree=final_colsample_bytree,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        if args.tune_min_child_weight:
            mcw_grid = _parse_float_list(args.min_child_weights)
            final_min_child_weight, _ = tune_min_child_weight(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                min_child_weights=mcw_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                max_depth=final_max_depth,
                subsample=final_subsample,
                colsample_bytree=final_colsample_bytree,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        if args.tune_subsample:
            sub_grid = _parse_float_list(args.subsamples)
            final_subsample, _ = tune_subsample(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                subsamples=sub_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                max_depth=final_max_depth,
                min_child_weight=final_min_child_weight,
                colsample_bytree=final_colsample_bytree,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        if args.tune_colsample_bytree:
            ctb_grid = _parse_float_list(args.colsample_bytree_values)
            final_colsample_bytree, _ = tune_colsample_bytree(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                colsample_bytrees=ctb_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                max_depth=final_max_depth,
                min_child_weight=final_min_child_weight,
                subsample=final_subsample,
                reg_lambda=final_reg_lambda,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        if args.tune_reg_lambda:
            rl_grid = _parse_float_list(args.reg_lambdas)
            final_reg_lambda, _ = tune_reg_lambda(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                reg_lambdas=rl_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                max_depth=final_max_depth,
                min_child_weight=final_min_child_weight,
                subsample=final_subsample,
                colsample_bytree=final_colsample_bytree,
                gamma=final_gamma,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        if args.tune_gamma:
            g_grid = _parse_float_list(args.gammas)
            final_gamma, _ = tune_gamma(
                train_pool=train_pool,
                all_dates=all_dates,
                train_df=train_df,
                val_df=val_df,
                gammas=g_grid,
                n_estimators=final_n_estimators,
                learning_rate=final_learning_rate,
                max_depth=final_max_depth,
                min_child_weight=final_min_child_weight,
                subsample=final_subsample,
                colsample_bytree=final_colsample_bytree,
                reg_lambda=final_reg_lambda,
                cv_folds=args.cv_folds,
                early_stopping_rounds=args.early_stopping_rounds,
                random_state=args.random_state,
                mean_ic_close_tol=args.mean_ic_tie_tol,
            )

        print(
            ">> Training final XGBoost "
            f"(n_estimators_cap={final_n_estimators}, learning_rate={final_learning_rate:g}, "
            f"max_depth={final_max_depth}, min_child_weight={final_min_child_weight:g}, "
            f"subsample={final_subsample:g}, colsample_bytree={final_colsample_bytree:g}, "
            f"reg_lambda={final_reg_lambda:g}, gamma={final_gamma:g})"
        )
        model = train_model(
            train_df,
            val_df,
            n_estimators=final_n_estimators,
            learning_rate=final_learning_rate,
            max_depth=final_max_depth,
            min_child_weight=final_min_child_weight,
            subsample=final_subsample,
            colsample_bytree=final_colsample_bytree,
            reg_lambda=final_reg_lambda,
            gamma=final_gamma,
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
        print(f"   weight summary: min={out['weight'].min():.4f} "
              f"max={out['weight'].max():.4f} sum={out['weight'].sum():.4f}")


if __name__ == "__main__":
    main()
