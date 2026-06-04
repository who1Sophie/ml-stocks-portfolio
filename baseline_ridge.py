"""
Regularized linear baseline for the CSI500 stock-selection competition.

1. Load data/prices.parquet (and optional index for feature modules that need it).
2. Build features + forward target via ``--features-module`` (default ``features_1``).
3. **Time-series CV** (default ``--cv-folds 8``): embargoed validation blocks; one rank-IC
   per fold. Hyperparameters maximize **mean CV IC**; ties break on **lower std of fold ICs**.
4. Refit the winning configuration on **all** of ``train_pool``; predict on ``--as-of``.
5. Portfolio: top-K names, score-weighted with the 10% cap.

``--cv-folds 0``: legacy single tail holdout (same geometry as before CV was added).

Usage
-----
  python baseline_ridge.py --out submissions/ridge_week1.csv
  python baseline_ridge.py --features-module features_1 --cv-folds 8
  python baseline_ridge.py --as-of 20260503 --top-k 35 --out submission.csv  # override default 30
  python baseline_ridge.py --estimator elasticnet --scaler robust --recency-half-life 60 \\
      --alphas 0.0001,0.001,0.01 --l1-ratios 0.2,0.5,0.8
"""
from __future__ import annotations

import argparse
import importlib
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

DATA_DIR = Path(__file__).parent / "data"
VAL_DAYS = 10
EMBARGO_DAYS = 5
MIN_TRAIN_DATES = 20
MIN_STOCKS = 30
MAX_WEIGHT = 0.10
DEFAULT_TOP_K = 30  # CSI500 minimum names with positive weight; full invest in exactly 30 names
DEFAULT_CV_FOLDS = 8
FEATURE_MODULE_DEFAULT = "features_1"


def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    """Mean cross-sectional Spearman IC over validation days (one scalar per fold)."""
    ics: list[float] = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else float("nan")


def rank_ic_mean_std(
    y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray
) -> tuple[float, float]:
    """Per-day cross-sectional Spearman IC; return (mean, sample std across days)."""
    daily: list[float] = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            daily.append(float(rho))
    if not daily:
        return float("nan"), float("nan")
    arr = np.asarray(daily, dtype=float)
    mean_ic = float(np.mean(arr))
    std_ic = 0.0 if arr.size == 1 else float(np.std(arr, ddof=1))
    return mean_ic, std_ic


def _cv_fold_ic_std(ics: Sequence[float]) -> float:
    arr = np.asarray(ics, dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _is_better_cv_score(
    mean_new: float,
    std_new: float,
    mean_best: float,
    std_best: float,
) -> bool:
    """Prefer higher mean CV IC; ties: lower std across folds."""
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
    """(val_start_idx, val_end_idx_exclusive, train_end_idx_exclusive) into sorted ``all_dates``."""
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


def recency_sample_weights(dates: pd.Series, half_life_trading_days: float) -> np.ndarray:
    """Larger weight for more recent rows; half-life in trading days."""
    d = pd.to_datetime(dates)
    uniq_sorted = np.sort(d.unique())
    idx_map = {pd.Timestamp(t): i for i, t in enumerate(uniq_sorted)}
    age = d.map(lambda x: idx_map[pd.Timestamp(x)]).to_numpy(dtype=float)
    max_age = float(age.max())
    lag = max_age - age
    return np.power(0.5, lag / float(half_life_trading_days))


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


def _make_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaler {name!r}")


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_path: str) -> pd.DataFrame:
    bf = feat.build_features
    if len(inspect.signature(bf).parameters) == 1:
        return bf(prices)
    index_df = pd.read_parquet(index_path)
    print(f"Loading {index_path}: {len(index_df):,} rows", flush=True)
    return bf(prices, index_df)


def _make_sklearn_model(
    estimator: str,
    *,
    alpha: float,
    l1_ratio: float | None,
    epsilon: float | None,
):
    if estimator == "ridge":
        return Ridge(alpha=float(alpha), fit_intercept=True)
    if estimator == "elasticnet":
        assert l1_ratio is not None
        return ElasticNet(
            alpha=float(alpha),
            l1_ratio=float(l1_ratio),
            fit_intercept=True,
            max_iter=50_000,
            random_state=0,
        )
    if estimator == "huber":
        assert epsilon is not None
        return HuberRegressor(
            epsilon=float(epsilon),
            alpha=float(alpha),
            fit_intercept=True,
            max_iter=200,
        )
    raise ValueError(f"Unknown estimator {estimator!r}")


def _fit_linear_pipe(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    estimator: str,
    scaler_name: str,
    alpha: float,
    l1_ratio: float | None,
    epsilon: float | None,
    recency_half_life: float | None,
) -> Pipeline:
    model = _make_sklearn_model(estimator, alpha=alpha, l1_ratio=l1_ratio, epsilon=epsilon)
    pipe = Pipeline([("scaler", _make_scaler(scaler_name)), ("linear", model)])
    X_tr = train_df[feature_columns]
    y_tr = train_df[target_column]
    fit_kw: dict[str, Any] = {}
    if recency_half_life is not None and recency_half_life > 0:
        fit_kw["linear__sample_weight"] = recency_sample_weights(train_df["date"], recency_half_life)
    pipe.fit(X_tr, y_tr, **fit_kw)
    return pipe


def _param_config_to_dict(
    estimator: str, alpha: float, l1_ratio: float | None, epsilon: float | None
) -> dict[str, Any]:
    d: dict[str, Any] = {"estimator": estimator, "alpha": float(alpha)}
    if estimator == "elasticnet" and l1_ratio is not None:
        d["l1_ratio"] = float(l1_ratio)
    if estimator == "huber" and epsilon is not None:
        d["epsilon"] = float(epsilon)
    return d


def _build_param_grid(
    estimator: str,
    alphas: np.ndarray,
    l1_ratios: list[float] | None,
    huber_epsilons: np.ndarray,
) -> list[tuple[float, float | None, float | None]]:
    """List of (alpha, l1_ratio or None, epsilon or None)."""
    if estimator == "ridge":
        return [(float(a), None, None) for a in alphas]
    if estimator == "elasticnet":
        ratios = l1_ratios or [0.5]
        return [(float(a), float(l1), None) for a in alphas for l1 in ratios]
    if estimator == "huber":
        return [(float(a), None, float(eps)) for a in alphas for eps in huber_epsilons]
    raise ValueError(f"Unknown estimator {estimator!r}")


def run_cv_for_config(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    *,
    n_folds: int,
    val_days: int,
    embargo_days: int,
    feature_columns: list[str],
    target_column: str,
    estimator: str,
    scaler_name: str,
    alpha: float,
    l1_ratio: float | None,
    epsilon: float | None,
    recency_half_life: float | None,
) -> list[float]:
    need = _min_dates_for_ts_cv(n_folds, val_days, embargo_days)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs >= {need} trading days in train_pool for {n_folds} folds "
            f"(got {len(all_dates)}). Use --cv-folds 0, fewer folds, or download more history."
        )
    fold_ics: list[float] = []
    for i in range(n_folds):
        tr, va = time_series_cv_split(
            train_pool,
            all_dates,
            i,
            n_folds,
            val_days=val_days,
            embargo_days=embargo_days,
        )
        if len(va) < 1:
            fold_ics.append(float("nan"))
            continue
        pipe = _fit_linear_pipe(
            tr,
            feature_columns,
            target_column,
            estimator=estimator,
            scaler_name=scaler_name,
            alpha=alpha,
            l1_ratio=l1_ratio,
            epsilon=epsilon,
            recency_half_life=recency_half_life,
        )
        pred = pipe.predict(va[feature_columns])
        ic = rank_ic(va[target_column].to_numpy(), pred, va["date"].to_numpy())
        fold_ics.append(ic)
        v0, v1 = va["date"].min().date(), va["date"].max().date()
        print(
            f"   CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}",
            flush=True,
        )
    return fold_ics


def fit_linear_by_val_ic(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    estimator: str,
    scaler_name: str,
    alphas: np.ndarray,
    l1_ratios: list[float] | None,
    huber_epsilons: np.ndarray,
    recency_half_life: float | None,
) -> tuple[Pipeline, dict, float, float]:
    """Single holdout: sweep grid; return best pipe, params, val mean IC, daily IC std."""
    best_pipe: Pipeline | None = None
    best_mean_ic = float("-inf")
    best_std_ic = float("nan")
    best_params: dict[str, Any] = {}

    combos = _build_param_grid(estimator, alphas, l1_ratios, huber_epsilons)
    for alpha, l1_ratio, epsilon in combos:
        pipe = _fit_linear_pipe(
            train_df,
            feature_columns,
            target_column,
            estimator=estimator,
            scaler_name=scaler_name,
            alpha=alpha,
            l1_ratio=l1_ratio,
            epsilon=epsilon,
            recency_half_life=recency_half_life,
        )
        pred = pipe.predict(val_df[feature_columns])
        mean_ic, std_ic = rank_ic_mean_std(
            val_df[target_column].to_numpy(), pred, val_df["date"].to_numpy()
        )
        if best_pipe is None or _is_better_cv_score(mean_ic, std_ic, best_mean_ic, best_std_ic):
            best_mean_ic = mean_ic
            best_std_ic = std_ic
            best_params = _param_config_to_dict(estimator, alpha, l1_ratio, epsilon)
            best_pipe = pipe

    assert best_pipe is not None
    return best_pipe, best_params, best_mean_ic, best_std_ic


def _parse_float_list(s: str | None, default: list[float]) -> list[float]:
    if not s or not str(s).strip():
        return list(default)
    return [float(x.strip()) for x in str(s).split(",") if x.strip()]


def _parse_alpha_grid(s: str | None) -> np.ndarray:
    if s and str(s).strip():
        return np.array(_parse_float_list(s, []))
    return np.logspace(-3, 4, num=16)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Linear baselines (Ridge / ElasticNet / Huber); optional feature module + CV."
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument(
        "--index",
        default=str(DATA_DIR / "index.parquet"),
        help="Passed to build_features when the feature module needs benchmark bars.",
    )
    p.add_argument(
        "--features-module",
        default=FEATURE_MODULE_DEFAULT,
        metavar="NAME",
        help="Importable module (e.g. features_1, features, features_orig).",
    )
    p.add_argument("--as-of", default=None, help="YYYYMMDD; defaults to latest date in data")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out", default="submission_ridge.csv")
    p.add_argument(
        "--estimator",
        choices=("ridge", "elasticnet", "huber"),
        default="ridge",
        help="Linear learner; tuned by CV mean rank IC (tie: lower std across folds).",
    )
    p.add_argument(
        "--scaler",
        choices=("standard", "robust"),
        default="standard",
        help="RobustScaler dampens extreme ticks (often helps in equity panels).",
    )
    p.add_argument(
        "--alphas",
        default=None,
        help="Comma-separated regularization strengths. "
        "Default ridge/elasticnet: logspace -3..4 (16 pts). Huber default: 1e-4..1 (9 pts).",
    )
    p.add_argument(
        "--l1-ratios",
        default="0.5",
        help="Comma-separated l1_ratio grid for elasticnet (ignored for ridge/huber).",
    )
    p.add_argument(
        "--huber-epsilon",
        default="1.35",
        help="Comma-separated epsilon grid for Huber (ignored unless --estimator huber).",
    )
    p.add_argument("--val-days", type=int, default=VAL_DAYS, help="Validation span (trading days).")
    p.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS, help="Embargo between train and val.")
    p.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        metavar="K",
        help=(
            f"Time-series CV folds (default {DEFAULT_CV_FOLDS}). "
            "0 = single tail holdout for hyperparameter selection (no fold CV)."
        ),
    )
    p.add_argument(
        "--recency-half-life",
        type=float,
        default=0.0,
        help="If >0, exponentially down-weight older training rows (half-life in trading days).",
    )
    args = p.parse_args()

    val_days = int(args.val_days)
    embargo_days = int(args.embargo_days)
    cv_folds = int(args.cv_folds)
    if val_days < 1 or embargo_days < 0:
        p.error("--val-days must be >=1 and --embargo-days must be >=0.")
    if cv_folds < 0 or cv_folds == 1:
        p.error("--cv-folds must be 0 or >= 2")

    if args.estimator == "elasticnet":
        alphas = _parse_alpha_grid(args.alphas)
        l1_ratios = _parse_float_list(args.l1_ratios, [0.5])
    elif args.estimator == "huber":
        if args.alphas and str(args.alphas).strip():
            alphas = np.array(_parse_float_list(args.alphas, []))
        else:
            alphas = np.logspace(-4, 0, num=9)
        huber_epsilons = np.array(_parse_float_list(args.huber_epsilon, [1.35]))
        l1_ratios = None
    else:
        alphas = _parse_alpha_grid(args.alphas)
        l1_ratios = None
        huber_epsilons = np.array([1.35])

    if args.estimator != "huber":
        huber_epsilons = np.array([1.35])

    recency_hl = float(args.recency_half_life)
    recency_hl = recency_hl if recency_hl > 0 else None

    try:
        feat = importlib.import_module(args.features_module)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import --features-module {args.features_module!r}: {e}\n"
            "Use a module name without .py (e.g. features_1, features)."
        ) from e

    feature_columns = list(feat.FEATURE_COLUMNS)
    target_column = feat.TARGET_COLUMN
    forward_h = int(feat.FORWARD_HORIZON)
    training_frame = feat.training_frame
    prediction_frame = feat.prediction_frame

    prices = pd.read_parquet(args.prices)
    print(
        f"Loading {args.prices}: {len(prices):,} rows | features-module={args.features_module} "
        f"({len(feature_columns)} cols)",
        flush=True,
    )

    panel = _build_feature_panel(feat, prices, args.index)
    as_of_ts = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
    trading_dates = np.sort(panel["date"].unique())
    as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
    cutoff_idx = max(0, as_of_idx - forward_h)
    train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
    train_pool = training_frame(panel, max_date=train_cutoff)

    all_dates = np.sort(train_pool["date"].unique())
    min_hist = val_days + embargo_days + MIN_TRAIN_DATES
    if len(all_dates) < min_hist:
        raise RuntimeError("Not enough dates to train; download more history.")

    val_start = pd.Timestamp(all_dates[-val_days])
    train_end = pd.Timestamp(all_dates[-(val_days + embargo_days + 1)])
    train_df = train_pool[train_pool["date"] <= train_end]
    val_df = train_pool[train_pool["date"] >= val_start]

    print(f"train_pool: {len(train_pool):,} rows up to {train_cutoff.date()}", flush=True)
    print(
        f"holdout geometry: train rows up to {train_end.date()}, "
        f"embargo {embargo_days} d, val from {val_start.date()} (legacy / diagnostics)",
        flush=True,
    )

    best_params: dict[str, Any] | None = None
    best_cv_mean = float("-inf")
    best_cv_std = float("nan")
    best_fold_ics: list[float] | None = None
    model: Pipeline

    combos = _build_param_grid(args.estimator, alphas, l1_ratios, huber_epsilons)
    n_combo = len(combos)

    if cv_folds >= 2:
        need_cv = _min_dates_for_ts_cv(cv_folds, val_days, embargo_days)
        if len(all_dates) < need_cv:
            raise RuntimeError(
                f"train_pool has {len(all_dates)} trading days; --cv-folds {cv_folds} "
                f"needs at least {need_cv}. Use --cv-folds 0, fewer folds, or more history."
            )
        print(
            f">> Time-series CV: {cv_folds} folds | val_days={val_days} embargo_days={embargo_days}",
            flush=True,
        )
        for j, (alpha, l1_ratio, epsilon) in enumerate(combos):
            if n_combo > 1:
                print(
                    f"\n>> CV trial {j + 1}/{n_combo} alpha={alpha} "
                    f"l1_ratio={l1_ratio} epsilon={epsilon}",
                    flush=True,
                )
            fold_ics = run_cv_for_config(
                train_pool,
                all_dates,
                n_folds=cv_folds,
                val_days=val_days,
                embargo_days=embargo_days,
                feature_columns=feature_columns,
                target_column=target_column,
                estimator=args.estimator,
                scaler_name=args.scaler,
                alpha=alpha,
                l1_ratio=l1_ratio,
                epsilon=epsilon,
                recency_half_life=recency_hl,
            )
            arr = np.asarray(fold_ics, dtype=float)
            valid = arr[~np.isnan(arr)]
            if valid.size == 0:
                cv_mean, cv_std_fold = float("nan"), float("nan")
            else:
                cv_mean = float(np.mean(valid))
                cv_std_fold = _cv_fold_ic_std(list(valid))
            print(
                f"   -> CV mean IC = {cv_mean:.4f}, CV std (across folds) = {cv_std_fold:.4f}",
                flush=True,
            )
            if best_params is None or _is_better_cv_score(
                cv_mean, cv_std_fold, best_cv_mean, best_cv_std
            ):
                best_cv_mean = cv_mean
                best_cv_std = cv_std_fold
                best_fold_ics = fold_ics
                best_params = _param_config_to_dict(args.estimator, alpha, l1_ratio, epsilon)
                best_params["scaler"] = args.scaler
                if recency_hl is not None:
                    best_params["recency_half_life"] = recency_hl

        assert best_params is not None and best_fold_ics is not None
        print("\n>> Best configuration (highest CV mean IC; tie-break lower std across folds):", flush=True)
        print(f"   {best_params}", flush=True)
        print(f"   CV mean IC = {best_cv_mean:.4f}  |  CV std = {best_cv_std:.4f}", flush=True)
        for i, ic in enumerate(best_fold_ics):
            print(f"   fold {i + 1}/{cv_folds}: rank IC = {ic:.4f}", flush=True)

        print("\n>> Refitting best configuration on full train_pool", flush=True)
        bp = {k: v for k, v in best_params.items() if k not in ("scaler", "recency_half_life")}
        model = _fit_linear_pipe(
            train_pool,
            feature_columns,
            target_column,
            estimator=str(bp["estimator"]),
            scaler_name=args.scaler,
            alpha=float(bp["alpha"]),
            l1_ratio=float(bp["l1_ratio"]) if bp.get("l1_ratio") is not None else None,
            epsilon=float(bp["epsilon"]) if bp.get("epsilon") is not None else None,
            recency_half_life=recency_hl,
        )
    else:
        print(
            f">> Hyperparameter selection: single holdout ( --cv-folds 0 ) "
            f"val_days={val_days} embargo_days={embargo_days}",
            flush=True,
        )
        model, best_params, val_ic_mean, val_ic_std = fit_linear_by_val_ic(
            train_df,
            val_df,
            feature_columns,
            target_column,
            estimator=args.estimator,
            scaler_name=args.scaler,
            alphas=alphas,
            l1_ratios=l1_ratios,
            huber_epsilons=huber_epsilons,
            recency_half_life=recency_hl,
        )
        best_params = dict(best_params)
        best_params["estimator"] = args.estimator
        best_params["scaler"] = args.scaler
        if recency_hl is not None:
            best_params["recency_half_life"] = recency_hl
        std_txt = f"{val_ic_std:.4f}" if not np.isnan(val_ic_std) else "nan"
        print(
            f"estimator={args.estimator} scaler={args.scaler} "
            f"holdout_rank_IC_mean={val_ic_mean:.4f} holdout_daily_IC_std={std_txt}",
            flush=True,
        )
        print(f">> Best params: {best_params}", flush=True)
        print("\n>> Refitting best configuration on full train_pool", flush=True)
        model = _fit_linear_pipe(
            train_pool,
            feature_columns,
            target_column,
            estimator=args.estimator,
            scaler_name=args.scaler,
            alpha=float(best_params["alpha"]),
            l1_ratio=float(best_params["l1_ratio"]) if best_params.get("l1_ratio") is not None else None,
            epsilon=float(best_params["epsilon"]) if best_params.get("epsilon") is not None else None,
            recency_half_life=recency_hl,
        )

    pred_df = prediction_frame(panel, as_of=args.as_of)
    if pred_df.empty:
        raise RuntimeError(f"No rows available for as_of={args.as_of}. Check data.")
    pred_date = pred_df["date"].iloc[0]
    print(f"as of {pred_date.date()}, scoring {len(pred_df)} stocks", flush=True)

    pred_df = pred_df.assign(score=model.predict(pred_df[feature_columns]))
    scores = pred_df.set_index("stock_code")["score"]
    weights = build_portfolio(scores, top_k=args.top_k)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} names to {out_path}", flush=True)


if __name__ == "__main__":
    main()
