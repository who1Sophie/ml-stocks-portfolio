"""
XGBoost baseline for the CSI500 stock-selection competition.

Pipeline
--------
1. Load data/prices.parquet
2. Build features + 5-day forward target (``--features-module``: default ``features``, or ``features_orig``)
3. Optional: time-series CV — several non-overlapping validation windows at the end
   of the train pool, each separated from training by `EMBARGO_DAYS` (and from the
   next validation block by the same embargo)
4. Train a final XGBoost model (single holdout: last `VAL_DAYS` + embargo) for the
   submission; CV is for reporting stability of rank IC across windows
5. Predict on the most recent date
6. Build a portfolio: top-K names, score-weighted with the 10% cap

Usage
-----
  python baseline_xgboost.py                       # predict from latest data
  python baseline_xgboost.py --as-of 20260503      # predict as of a given date
  python baseline_xgboost.py --features-module features_orig --as-of 20260503 --out submissions/week1.csv
  python baseline_xgboost.py --top-k 50 --out submissions/week1.csv
  FEATURE_PRESET=doc_suggested python baseline_xgboost.py
  python baseline_xgboost.py --features-module features_presets --feature-preset plus_index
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
LOG_ROOT = Path(__file__).parent / "logs"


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


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
    min_child_weight: float,
    reg_lambda: float,
    reg_alpha: float,
    gamma: float,
    early_stopping_rounds: int,
    random_state: int | None,
) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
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
            "XGBoost baseline — fixed hyperparameters only. "
            "For --tune-lr / --tune-max-depth / etc., use tune_bsl_xgboost.py "
            "(same flags plus tuning stages)."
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
        default="features",
        metavar="NAME",
        help=(
            "Importable module with FEATURE_COLUMNS, build_features, training_frame, "
            "prediction_frame (e.g. features, features_orig). "
            "Original columns: use features_orig (build_features prices-only)."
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
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--n-estimators", type=int, default=400)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample-bytree", type=float, default=0.8)
    p.add_argument("--min-child-weight", type=float, default=10.0)
    p.add_argument("--reg-lambda", type=float, default=1.0)
    p.add_argument("--reg-alpha", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--early-stopping-rounds", type=int, default=30)
    p.add_argument("--random-state", type=int, default=None)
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
                "Put --feature-preset immediately after ``python baseline_xgboost.py``."
            )

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    train_log = LOG_ROOT / "tune_train" / f"{ts}.log"
    eval_log = LOG_ROOT / "tune_eval" / ts / "log"

    with _tee_stdio_to_file(train_log):
        print(f">> tune_xgboost.py | logs: train={train_log} eval={eval_log}")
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
        as_of_ts = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
        trading_dates = np.sort(panel["date"].unique())
        as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
        cutoff_idx = max(0, as_of_idx - FORWARD_HORIZON)
        train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
        train_pool = training_frame(panel, max_date=train_cutoff)

        all_dates = np.sort(train_pool["date"].unique())
        if len(all_dates) < VAL_DAYS + EMBARGO_DAYS + 20:
            raise RuntimeError("Not enough dates to train; download more history.")
        val_start = pd.Timestamp(all_dates[-VAL_DAYS])
        train_end = pd.Timestamp(all_dates[-(VAL_DAYS + EMBARGO_DAYS + 1)])
        train_df = train_pool[train_pool["date"] <= train_end]
        val_df = train_pool[train_pool["date"] >= val_start]
        print(f"   train: {len(train_df):,} rows up to {train_end.date()}")
        print(f"   embargo: {EMBARGO_DAYS} trading days (discarded)")
        print(f"   val:   {len(val_df):,} rows from {val_start.date()}")

        print(">> Training XGBoost (tuned hyperparameters)")
        model = train_model(
            train_df,
            val_df,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            min_child_weight=args.min_child_weight,
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            gamma=args.gamma,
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
