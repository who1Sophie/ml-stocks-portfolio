"""
Random Forest (sklearn) baseline for the CSI500 stock-selection competition.

* **Time-series CV** (default `--cv-folds 8`): same embargoed blocks as LightGBM /
  Ridge. Each grid trial is scored by **mean rank IC** across folds; **tie-break**:
  **lower** std of fold ICs. Folds print for the **winning** trial only (unless
  `--verbose-folds` with small grids).

* **Hyperparameter grid**: comma-separated `--n-estimators`, `--max-depth`, `--min-samples-leaf`
  (Cartesian product). Defaults are a **wide** starter grid; narrow flags for quick runs.

* **Refit**: winner refits on **full** ``train_pool`` before writing CSV.

* **`--cv-folds 0`**: legacy single tail **holdout** (last VAL_DAYS + embargo), pick best by
  that holdout rank IC (faster).

Usage
-----
  python baseline_randomforest.py --features-module features_1 --out submissions/rf.csv
  python baseline_randomforest.py --cv-folds 0 --n-estimators 400 --max-depth 12
  python baseline_randomforest.py --cv-folds 8 --verbose-folds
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

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

from feature_2 import apply_feature_preset_from_argv, list_feature_presets

apply_feature_preset_from_argv()

from features import FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON, prediction_frame, training_frame

DATA_DIR = Path(__file__).parent / "data"
FEATURE_PRESET_MODULES = frozenset({"features_presets"})
VAL_DAYS = 10
EMBARGO_DAYS = 5
MIN_TRAIN_DATES = 20
MIN_STOCKS = 30
MAX_WEIGHT = 0.10
DEFAULT_TOP_K = 50
DEFAULT_CV_FOLDS = 8
LOG_ROOT = Path(__file__).parent / "logs"

# Default **wide** tuning grid (override with CLI comma-lists).
DEFAULT_N_ESTIMATORS_GRID = "300,450,600,800,1000"
DEFAULT_MAX_DEPTH_GRID = "8,12,16,24,none"
DEFAULT_MIN_SAMPLES_LEAF_GRID = "8,20,50,120"


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    bf = feat.build_features
    if len(inspect.signature(bf).parameters) == 1:
        return bf(prices)
    return bf(prices, index_df)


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


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    ics: list[float] = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else float("nan")


def _cv_fold_ic_std(ics: Sequence[float]) -> float:
    arr = np.asarray([x for x in ics if not np.isnan(x)], dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _is_better_cv(mean_new: float, std_new: float, mean_best: float, std_best: float) -> bool:
    if np.isnan(mean_new):
        return False
    if mean_new > mean_best + 1e-12:
        return True
    if mean_new < mean_best - 1e-12:
        return False
    if np.isnan(std_new):
        return False
    if np.isnan(std_best):
        return True
    return std_new + 1e-12 < std_best


def _ts_cv_fold_bounds(
    n_dates: int,
    fold_index: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[int, int, int]:
    start_i = n_dates - (fold_index + 1) * val_days - fold_index * embargo_days
    end_i = n_dates - fold_index * val_days - fold_index * embargo_days
    train_end_excl = start_i - embargo_days
    return start_i, end_i, train_end_excl


def _min_dates_for_ts_cv(n_folds: int, val_days: int, embargo_days: int) -> int:
    return n_folds * val_days + n_folds * embargo_days + MIN_TRAIN_DATES


def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(all_dates)
    start_i, end_i, train_end_excl = _ts_cv_fold_bounds(
        n, fold_index, val_days=val_days, embargo_days=embargo_days
    )
    if start_i < 0 or train_end_excl < MIN_TRAIN_DATES:
        raise RuntimeError(
            f"CV fold {fold_index}: not enough history (n_dates={n}, "
            f"need >= {_min_dates_for_ts_cv(n_folds, val_days, embargo_days)})"
        )
    train_dates = all_dates[:train_end_excl]
    val_dates = all_dates[start_i:end_i]
    train_df = train_pool[train_pool["date"].isin(train_dates)]
    val_df = train_pool[train_pool["date"].isin(val_dates)]
    return train_df, val_df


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
    assert abs(w.sum() - 1.0) < 1e-6
    assert (w <= MAX_WEIGHT + 1e-9).all()
    assert (w > 0).sum() >= MIN_STOCKS
    return w


def _parse_int_or_none_list(raw: str | None, *, default: int | None) -> list[int | None]:
    if raw is None or not str(raw).strip():
        return [default]
    out: list[int | None] = []
    for part in str(raw).split(","):
        p = part.strip().lower()
        if p in ("none", "null", "-1"):
            out.append(None)
        else:
            out.append(int(p))
    return out


def _parse_int_list(raw: str | None, *, default: int) -> list[int]:
    if raw is None or not str(raw).strip():
        return [default]
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def _parse_max_features(s: str) -> float | str | int:
    t = (s or "").strip().lower()
    if t == "sqrt":
        return "sqrt"
    if t == "log2":
        return "log2"
    try:
        v = float(t)
        if v > 1.0 and float(int(v)) == v:
            return int(v)
        return v
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid --max-features {s!r}") from e


def _make_rf(
    *,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    min_samples_split: int,
    max_features,
    max_samples: float | None,
    bootstrap: bool,
    n_jobs: int,
    random_state: int | None,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        max_samples=max_samples,
        bootstrap=bootstrap,
        n_jobs=n_jobs,
        random_state=random_state,
    )


def run_rf_cv(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    *,
    n_folds: int,
    val_days: int,
    embargo_days: int,
    feature_cols: list[str],
    target_col: str,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    min_samples_split: int,
    max_features,
    max_samples: float | None,
    bootstrap: bool,
    n_jobs: int,
    random_state: int | None,
    verbose_folds: bool,
) -> list[float]:
    need = _min_dates_for_ts_cv(n_folds, val_days, embargo_days)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs at least {need} trading days in train_pool for "
            f"{n_folds} folds (got {len(all_dates)}). Use --cv-folds 0 or fewer folds."
        )
    fold_ics: list[float] = []
    for i in range(n_folds):
        tr, va = time_series_cv_split(
            train_pool, all_dates, i, n_folds, val_days=val_days, embargo_days=embargo_days
        )
        rf = _make_rf(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features,
            max_samples=max_samples,
            bootstrap=bootstrap,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        rf.fit(tr[feature_cols], tr[target_col])
        pred = rf.predict(va[feature_cols])
        ic = rank_ic(va[target_col].to_numpy(), pred, va["date"].to_numpy())
        fold_ics.append(ic)
        if verbose_folds:
            v0, v1 = va["date"].min().date(), va["date"].max().date()
            print(f"      CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}", flush=True)
    return fold_ics


def main() -> None:
    p = argparse.ArgumentParser(description="Random Forest baseline (sklearn) for CSI500.")
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument("--features-module", default="features", metavar="NAME")
    p.add_argument("--as-of", default=None)
    p.add_argument(
        "--feature-preset",
        choices=list_feature_presets(),
        default=None,
        metavar="NAME",
        help="When using ``features_presets``.",
    )
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out", default="submission_rf.csv")
    p.add_argument(
        "--n-estimators",
        type=str,
        default=None,
        metavar="INT[,INT,...]",
        help=f"Comma-separated tree counts. Default grid: {DEFAULT_N_ESTIMATORS_GRID}.",
    )
    p.add_argument(
        "--max-depth",
        type=str,
        default=None,
        metavar="INT|none[,...]",
        help=f"Comma-separated max depths; ``none`` = unlimited. Default: {DEFAULT_MAX_DEPTH_GRID}.",
    )
    p.add_argument(
        "--min-samples-leaf",
        type=str,
        default=None,
        metavar="INT[,INT,...]",
        help=f"Comma-separated leaf mins. Default: {DEFAULT_MIN_SAMPLES_LEAF_GRID}.",
    )
    p.add_argument("--min-samples-split", type=int, default=2)
    p.add_argument("--max-features", type=str, default="sqrt")
    p.add_argument("--max-samples", type=float, default=0.8)
    p.add_argument("--no-bootstrap", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--random-state", type=int, default=None)
    p.add_argument("--val-days", type=int, default=VAL_DAYS)
    p.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS)
    p.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        metavar="K",
        help=(
            f"Time-series CV folds (default {DEFAULT_CV_FOLDS}). "
            "0 = single tail holdout for model selection (no fold CV)."
        ),
    )
    p.add_argument(
        "--verbose-folds",
        action="store_true",
        help="Print each fold's rank IC (can be noisy with a large grid).",
    )
    args = p.parse_args()

    _fm = args.features_module.strip()
    if _fm.endswith(".py"):
        _fm = _fm[:-3]
    args.features_module = _fm

    cv_folds = int(args.cv_folds)
    val_days = int(args.val_days)
    embargo_days = int(args.embargo_days)
    if cv_folds < 0 or cv_folds == 1:
        p.error("--cv-folds must be 0 or >= 2")
    if val_days < 1 or embargo_days < 0:
        p.error("--val-days must be >= 1 and --embargo-days >= 0")

    if args.feature_preset is not None and args.features_module in FEATURE_PRESET_MODULES:
        env_p = os.environ.get("FEATURE_PRESET", "").strip().lower()
        if env_p != args.feature_preset:
            p.error(
                f"--feature-preset {args.feature_preset!r} did not apply at import "
                f"(FEATURE_PRESET is {env_p or '(unset)'!r}). "
                "Put --feature-preset immediately after ``python baseline_randomforest.py``."
            )

    n_est_raw = args.n_estimators if args.n_estimators else DEFAULT_N_ESTIMATORS_GRID
    depth_raw = args.max_depth if args.max_depth else DEFAULT_MAX_DEPTH_GRID
    leaf_raw = args.min_samples_leaf if args.min_samples_leaf else DEFAULT_MIN_SAMPLES_LEAF_GRID

    n_est_l = [int(x.strip()) for x in str(n_est_raw).split(",") if x.strip()]
    depth_l = _parse_int_or_none_list(depth_raw, default=None)
    leaf_l = [int(x.strip()) for x in str(leaf_raw).split(",") if x.strip()]
    if not n_est_l or not depth_l or not leaf_l:
        p.error("Grid parse produced empty list; check comma-separated flags.")

    max_feat = _parse_max_features(args.max_features)
    bootstrap = not args.no_bootstrap
    max_samples = float(args.max_samples) if bootstrap else None
    if bootstrap and max_samples is not None and max_samples > 1.0 + 1e-9:
        p.error("--max-samples must be <= 1.0 when bootstrap=True")

    grid = list(itertools.product(n_est_l, depth_l, leaf_l))
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    train_log = LOG_ROOT / "rf_train" / f"{ts}.log"

    with _tee_stdio_to_file(train_log):
        print(f">> baseline_randomforest.py | log: {train_log}")
        print(f">> Loading {args.prices}")
        prices = pd.read_parquet(args.prices)
        print(
            f"   {len(prices):,} rows, {prices['stock_code'].nunique()} stocks, "
            f"{prices['date'].min().date()} → {prices['date'].max().date()}",
        )
        index_df = pd.read_parquet(args.index)
        print(f">> Loading index {args.index} ({len(index_df):,} rows)")

        global FEATURE_COLUMNS, TARGET_COLUMN, FORWARD_HORIZON, training_frame, prediction_frame
        try:
            feat = importlib.import_module(args.features_module)
        except ImportError as e:
            raise SystemExit(
                f"Cannot import --features-module {args.features_module!r}: {e}\n"
                "Example: ``features_orig``, ``features_1``, ``features``.",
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
        if len(all_dates) < val_days + embargo_days + MIN_TRAIN_DATES:
            raise RuntimeError("Not enough dates to train; download more history.")

        if cv_folds >= 2:
            need_cv = _min_dates_for_ts_cv(cv_folds, val_days, embargo_days)
            if len(all_dates) < need_cv:
                raise RuntimeError(
                    f"train_pool has {len(all_dates)} trading days; --cv-folds {cv_folds} "
                    f"needs at least {need_cv} with val_days={val_days} embargo_days={embargo_days}. "
                    "Use --cv-folds 0 or fewer folds."
                )

        best_mean = float("-inf")
        best_std = float("nan")
        best_params: dict | None = None
        best_fold_ics: list[float] | None = None

        print(
            f">> Hyperparameter grid: {len(grid)} trials "
            f"(n_est × depth × min_leaf). Selection: CV mean IC; tie-break lower CV std.",
        )
        if cv_folds >= 2:
            print(
                f">> Time-series CV: {cv_folds} folds | val_days={val_days} embargo_days={embargo_days}",
            )
        else:
            print(
                f">> Single holdout ( --cv-folds 0 ): val_days={val_days} embargo_days={embargo_days}",
            )

        val_start = pd.Timestamp(all_dates[-val_days])
        train_end = pd.Timestamp(all_dates[-(val_days + embargo_days + 1)])
        train_df_h = train_pool[train_pool["date"] <= train_end]
        val_df_h = train_pool[train_pool["date"] >= val_start]
        print(f"   (diag) tail train rows ≤ {train_end.date()} | val from {val_start.date()}")

        for j, (n_est, mdepth, mleaf) in enumerate(grid):
            print(
                f"\n   Trial {j + 1}/{len(grid)}: n_estimators={n_est} max_depth={mdepth} "
                f"min_samples_leaf={mleaf}",
                flush=True,
            )
            if cv_folds >= 2:
                fold_ics = run_rf_cv(
                    train_pool,
                    all_dates,
                    n_folds=cv_folds,
                    val_days=val_days,
                    embargo_days=embargo_days,
                    feature_cols=FEATURE_COLUMNS,
                    target_col=TARGET_COLUMN,
                    n_estimators=n_est,
                    max_depth=mdepth,
                    min_samples_leaf=mleaf,
                    min_samples_split=int(args.min_samples_split),
                    max_features=max_feat,
                    max_samples=max_samples,
                    bootstrap=bootstrap,
                    n_jobs=int(args.n_jobs),
                    random_state=args.random_state,
                    verbose_folds=bool(args.verbose_folds),
                )
                arr = np.asarray(fold_ics, dtype=float)
                valid = arr[~np.isnan(arr)]
                if valid.size == 0:
                    cv_mean, cv_std = float("nan"), float("nan")
                else:
                    cv_mean = float(np.mean(valid))
                    cv_std = _cv_fold_ic_std(list(valid))
                print(f"      CV mean IC = {cv_mean:.4f}  |  CV std (across folds) = {cv_std:.4f}", flush=True)
                if best_params is None or _is_better_cv(cv_mean, cv_std, best_mean, best_std):
                    best_mean = cv_mean
                    best_std = cv_std
                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": mdepth,
                        "min_samples_leaf": mleaf,
                    }
                    best_fold_ics = list(fold_ics)
            else:
                rf = _make_rf(
                    n_estimators=n_est,
                    max_depth=mdepth,
                    min_samples_leaf=mleaf,
                    min_samples_split=int(args.min_samples_split),
                    max_features=max_feat,
                    max_samples=max_samples,
                    bootstrap=bootstrap,
                    n_jobs=int(args.n_jobs),
                    random_state=args.random_state,
                )
                rf.fit(train_df_h[FEATURE_COLUMNS], train_df_h[TARGET_COLUMN])
                pred = rf.predict(val_df_h[FEATURE_COLUMNS])
                ic = rank_ic(
                    val_df_h[TARGET_COLUMN].to_numpy(),
                    pred,
                    val_df_h["date"].to_numpy(),
                )
                print(f"      holdout rank IC = {ic:.4f}", flush=True)
                std_single = 0.0
                if best_params is None or _is_better_cv(ic, std_single, best_mean, best_std):
                    best_mean = ic
                    best_std = std_single
                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": mdepth,
                        "min_samples_leaf": mleaf,
                    }
                    best_fold_ics = None

        assert best_params is not None

        if cv_folds >= 2:
            print("\n>> Best configuration (highest CV mean IC; tie-break lower std across folds):")
            print(f"   {best_params}")
            print(f"   CV mean IC = {best_mean:.4f}  |  CV std = {best_std:.4f}")
            if best_fold_ics:
                for i, ic in enumerate(best_fold_ics):
                    print(f"   fold {i + 1}/{cv_folds}: rank IC = {ic:.4f}")
        else:
            print(f"\n>> Best configuration (highest holdout rank IC): {best_params}")
            print(f"   holdout rank IC = {best_mean:.4f}")

        print(">> Refitting on full train_pool for submission")
        final_rf = _make_rf(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            min_samples_leaf=best_params["min_samples_leaf"],
            min_samples_split=int(args.min_samples_split),
            max_features=max_feat,
            max_samples=max_samples,
            bootstrap=bootstrap,
            n_jobs=int(args.n_jobs),
            random_state=args.random_state,
        )
        final_rf.fit(train_pool[FEATURE_COLUMNS], train_pool[TARGET_COLUMN])

        print(">> Predicting portfolio")
        pred_df = prediction_frame(panel, as_of=args.as_of)
        if pred_df.empty:
            raise RuntimeError(f"No rows available for as_of={args.as_of}.")
        pred_date = pred_df["date"].iloc[0]
        print(f"   as of {pred_date.date()}, scoring {len(pred_df)} stocks")

        pred_df = pred_df.assign(score=final_rf.predict(pred_df[FEATURE_COLUMNS]))
        scores = pred_df.set_index("stock_code")["score"]
        weights = build_portfolio(scores, top_k=args.top_k)

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
        out.to_csv(out_path, index=False)
        print(f">> Wrote {len(out)} names to {out_path}")
        print(
            f"   weight summary: min={out['weight'].min():.4f} max={out['weight'].max():.4f} "
            f"sum={out['weight'].sum():.4f}",
        )


if __name__ == "__main__":
    main()
