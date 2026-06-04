"""
Ensemble baselines from docs/2026-05-08_151530_ensemble-methods.md (**Method 1** and **Method 3**).

**Method 1 (``--blend-method uniform``):** cross-sectional z-score each member, then average.

**Method 1b (``--blend-method uniform_rank_pct``):** each **date**, linear rank percentile in **[0, 1]**
(best = 1) per member, then equally average across models.

**Method 2 (``--blend-method perf_softmax_ic``):** nonnegative weights from **softmax** of holdout rank IC
(or ``--member-metric-values`` from walk-forward). Supports ``--cv-folds`` 0–1 only (see ``--help``).

**Method 3:** learn nonnegative blend weights (sum = 1) on the **same** final holdout validation.
``simplex_mse`` minimizes mean squared error vs ``y`` on **raw** member predictions.
``simplex_ic`` maximizes mean validation rank IC using **per-date** z-scored preds (same recipe as
the uniform blend). Weights are then applied at prediction: raw linear combo for MSE, z-scored
combo for IC.

For each base learner, training matches the single-model baselines (embargo + holdout).
``build_portfolio`` selects top‑K names by blended score then assigns weights (**``--portfolio-weight-scheme``**): default **linear**
rank ladder (same as older ``baseline_xgboost.py`` behavior), optionally **rank_squared** or **rank_exp** ("abuse"
the distribution while enforcing the **10%** cap and **≥30** names rule).

Usage
-----
  python baseline_ensemble_uniform.py --models xgb,lgb,mlp --out submission_ens.csv
  python baseline_ensemble_uniform.py --blend-method simplex_mse --models xgb,lgb --out sub.csv
  python baseline_ensemble_uniform.py --blend-method simplex_ic --models xgb,lgb,mlp
  python baseline_ensemble_uniform.py --models xgb,lgb --as-of 20260421
  python baseline_ensemble_uniform.py --models xgb,lgb,mlp,lin --blend-method simplex_ic
  python baseline_ensemble_uniform.py --models xgb,lgb,rf,mlp --blend-method uniform_rank_pct --out sub_rank.csv
  python baseline_ensemble_uniform.py --models xgb,lgb,rf,mlp --blend-method perf_softmax_ic \\
      --member-metric-values xgb=0.04,lgb=0.05,rf=-0.01,mlp=0.02 ...

Defaults use ``features_1_nicholai`` for each member's feature module; override with
``--xgb-features``, ``--lgb-features``, ``--mlp-features``, ``--lin-features``, ``--rf-features``.
(``baseline_ridge.fit_linear_by_val_ic`` grid; flags ``--lin-estimator``, ``--lin-alphas``, …).
``rf`` is ``sklearn`` ``RandomForestRegressor``, fit on the train side of the holdout only (no val rows);
defaults match ``baseline_randomforest.py`` aside from the tree-count / depth / leaf flags you set.

For ``--cv-folds`` ≥ 2, runs **rolling** validation (non-overlapping val blocks, ``VAL_DAYS`` +
``EMBARGO_DAYS`` between blocks — same geometry as ``baseline_mlp.py``), prints per-fold rank IC
for each member and the z-scored **blend**, then mean ± std. Fold **0** is the most recent val
window. The submission CSV still uses one final fit on the usual last holdout + embargo.

``--feature-preset`` must appear immediately after the script name if you use
``features_presets`` (same rule as other baselines).

MLP defaults use a **single** configured architecture (no hyperparameter sweep) for speed;
match your tuned settings via ``--mlp-hidden``, ``--mlp-alpha``, etc.

Requires **numpy / pandas / scipy / xgboost / lightgbm** at import time; **sklearn** is loaded
when you include ``mlp``, ``lin``, or ``rf``. On some macOS setups, **import xgboost before lightgbm** (this file
does) to avoid rare native crashes during XGBoost ``fit``.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.stats import spearmanr

from baseline_ridge import fit_linear_by_val_ic, _parse_alpha_grid, _parse_float_list
from feature_2 import apply_feature_preset_from_argv, list_feature_presets

apply_feature_preset_from_argv()

DATA_DIR = Path(__file__).parent / "data"
FEATURE_PRESET_MODULES = frozenset({"features_presets"})
VAL_DAYS = 10
EMBARGO_DAYS = 5
DEFAULT_TOP_K = 50
MIN_STOCKS = 30
MAX_WEIGHT = 0.10
MIN_TRAIN_DATES = 20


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


def build_portfolio(
    scores: pd.Series,
    top_k: int = DEFAULT_TOP_K,
    *,
    weight_scheme: str = "linear",
    exp_temperature: float = 4.0,
) -> pd.Series:
    if weight_scheme not in ("linear", "rank_squared", "rank_exp"):
        raise ValueError("weight_scheme must be linear | rank_squared | rank_exp")

    if top_k < MIN_STOCKS:
        raise ValueError(f"top_k must be >= {MIN_STOCKS} (rule)")
    chosen = scores.sort_values(ascending=False).head(top_k).copy()
    ranks = np.arange(top_k, 0, -1, dtype=float)
    if weight_scheme == "linear":
        bases = ranks
    elif weight_scheme == "rank_squared":
        bases = ranks**2
    else:
        # Best name gets exponent of (T * K/K)=T; weakest gets lower mass.
        bases = np.exp(np.float64(exp_temperature) * ranks / float(top_k))

    bases = np.asarray(bases, dtype=float)
    s = float(bases.sum())
    if not np.isfinite(s) or s <= 0:
        raise ValueError("portfolio weight bases invalid (non-finite or zero sum)")
    w = pd.Series(bases / s, index=chosen.index)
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


def _module_name(s: str) -> str:
    s = s.strip()
    return s[:-3] if s.endswith(".py") else s


def _resolve_as_of_effective(
    want: pd.Timestamp | None,
    trading_dates: np.ndarray,
) -> pd.Timestamp:
    """Pick an actual ``panel['date']`` for prediction/training cutoff.

    If ``--as-of`` is a non-trading day (weekend/holiday), use the **latest session on or before**
    that calendar date. If it is after the last bar in data, use the last session.
    """
    td = np.sort(np.unique(np.asarray(trading_dates, dtype="datetime64[ns]")))
    if td.size == 0:
        raise RuntimeError("empty trading calendar in panel")
    last_dt = pd.Timestamp(td[-1])
    if want is None:
        return last_dt
    want_ts = pd.Timestamp(want).normalize()
    want64 = np.datetime64(want_ts)
    if want64 > td[-1]:
        print(
            f">> Note: --as-of {want_ts.date()} is after last panel date {last_dt.date()}; "
            f"using {last_dt.date()}",
            flush=True,
        )
        return last_dt
    i = int(np.searchsorted(td, want64, side="right") - 1)
    if i < 0:
        raise RuntimeError(
            f"--as-of {want_ts.date()} is before first panel date {pd.Timestamp(td[0]).date()}"
        )
    snapped = pd.Timestamp(td[i])
    if snapped.normalize() != want_ts:
        print(
            f">> Note: --as-of {want_ts.date()} is not a stock session; "
            f"using last session on or before that date: {snapped.date()}",
            flush=True,
        )
    return snapped


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    bf = feat.build_features
    if len(inspect.signature(bf).parameters) == 1:
        return bf(prices)
    return bf(prices, index_df)


def _fit_lgbm(
    model: lgb.LGBMRegressor,
    X_train,
    y_train,
    eval_set,
    *,
    early_stopping_rounds: int,
) -> None:
    fit_sig = inspect.signature(model.fit)
    kwargs: dict = {"X": X_train, "y": y_train, "eval_set": eval_set}
    if "callbacks" in fit_sig.parameters:
        kwargs["callbacks"] = [
            lgb.early_stopping(stopping_rounds=early_stopping_rounds),
            lgb.log_evaluation(period=0),
        ]
    else:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    model.fit(**kwargs)


def _train_xgb(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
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
        train_df[feature_columns],
        train_df[target_column],
        eval_set=[(val_df[feature_columns], val_df[target_column])],
        verbose=False,
    )
    return model


def _train_lgb(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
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
        train_df[feature_columns],
        train_df[target_column],
        [(val_df[feature_columns], val_df[target_column])],
        early_stopping_rounds=early_stopping_rounds,
    )
    return model


def _lin_grids_for_fit(args: argparse.Namespace) -> tuple[
    str,
    str,
    np.ndarray,
    list[float] | None,
    np.ndarray,
    float | None,
]:
    """Match ``baseline_ridge`` hyperparameter grids for the holdout sweep."""
    estimator = args.lin_estimator
    scaler_name = args.lin_scaler
    if estimator == "elasticnet":
        alphas = _parse_alpha_grid(args.lin_alphas)
        l1_ratios = _parse_float_list(args.lin_l1_ratios, [0.5])
        huber_epsilons = np.array([1.35])
        l1_out: list[float] | None = l1_ratios
    elif estimator == "huber":
        if args.lin_alphas and str(args.lin_alphas).strip():
            alphas = np.array(_parse_float_list(args.lin_alphas, []))
        else:
            alphas = np.logspace(-4, 0, num=9)
        huber_epsilons = np.array(_parse_float_list(args.lin_huber_epsilon, [1.35]))
        l1_out = None
    else:
        alphas = _parse_alpha_grid(args.lin_alphas)
        l1_out = None
        huber_epsilons = np.array([1.35])
    rh = float(args.lin_recency_half_life)
    recency = rh if rh > 0 else None
    return estimator, scaler_name, alphas, l1_out, huber_epsilons, recency


def _parse_rf_max_features(s: str) -> float | str | int:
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
        raise ValueError(f"Invalid --rf-max-features: {s!r}") from e


def _holdout_split(train_pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    all_dates = np.sort(train_pool["date"].unique())
    if len(all_dates) < VAL_DAYS + EMBARGO_DAYS + 20:
        raise RuntimeError("Not enough dates to train; download more history.")
    val_start = pd.Timestamp(all_dates[-VAL_DAYS])
    train_end = pd.Timestamp(all_dates[-(VAL_DAYS + EMBARGO_DAYS + 1)])
    train_df = train_pool[train_pool["date"] <= train_end]
    val_df = train_pool[train_pool["date"] >= val_start]
    return train_df, val_df, train_end, val_start


def _ts_cv_fold_bounds(
    n_dates: int,
    fold_index: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[int, int, int]:
    """Indices into sorted ``all_dates``: val [start_i:end_i), train is [:train_end_excl)."""
    start_i = n_dates - (fold_index + 1) * val_days - fold_index * embargo_days
    end_i = n_dates - fold_index * val_days - fold_index * embargo_days
    train_end_excl = start_i - embargo_days
    return start_i, end_i, train_end_excl


def _min_dates_for_ts_cv(n_folds: int) -> int:
    return n_folds * VAL_DAYS + n_folds * EMBARGO_DAYS + MIN_TRAIN_DATES


def _check_feature_preset(fm: str, args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.feature_preset is not None and _module_name(fm) in FEATURE_PRESET_MODULES:
        env_p = os.environ.get("FEATURE_PRESET", "").strip().lower()
        if env_p != args.feature_preset:
            parser.error(
                f"--feature-preset {args.feature_preset!r} did not apply at import "
                f"(FEATURE_PRESET is {env_p or '(unset)'!r}). "
                "Put --feature-preset immediately after ``python baseline_ensemble_uniform.py``."
            )


def _fit_member_model(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    args: argparse.Namespace,
    feature_columns: list[str],
    target_column: str,
):
    if name == "xgb":
        return _train_xgb(
            train_df,
            val_df,
            feature_columns,
            target_column,
            n_estimators=args.xgb_n_estimators,
            max_depth=args.xgb_max_depth,
            learning_rate=args.xgb_learning_rate,
            subsample=args.xgb_subsample,
            colsample_bytree=args.xgb_colsample_bytree,
            min_child_weight=args.xgb_min_child_weight,
            reg_lambda=args.xgb_reg_lambda,
            reg_alpha=args.xgb_reg_alpha,
            gamma=args.xgb_gamma,
            early_stopping_rounds=args.xgb_early_stopping_rounds,
            random_state=args.xgb_random_state,
        )
    if name == "lgb":
        return _train_lgb(
            train_df,
            val_df,
            feature_columns,
            target_column,
            boosting_type=args.lgb_boosting_type,
            n_estimators=args.lgb_n_estimators,
            max_depth=args.lgb_max_depth,
            num_leaves=args.lgb_num_leaves,
            learning_rate=args.lgb_learning_rate,
            subsample=args.lgb_subsample,
            subsample_freq=args.lgb_subsample_freq,
            colsample_bytree=args.lgb_colsample_bytree,
            min_child_samples=args.lgb_min_child_samples,
            min_split_gain=args.lgb_min_split_gain,
            reg_lambda=args.lgb_reg_lambda,
            reg_alpha=args.lgb_reg_alpha,
            max_bin=args.lgb_max_bin,
            early_stopping_rounds=args.lgb_early_stopping_rounds,
            random_state=args.lgb_random_state,
        )
    if name == "lin":
        est, scal, alphas, l1_ratios, huber_eps, recency = _lin_grids_for_fit(args)
        pipe, params, mean_ic, std_ic = fit_linear_by_val_ic(
            train_df,
            val_df,
            feature_columns,
            target_column,
            estimator=est,
            scaler_name=scal,
            alphas=alphas,
            l1_ratios=l1_ratios,
            huber_epsilons=huber_eps,
            recency_half_life=recency,
        )
        std_s = std_ic if np.isfinite(std_ic) else float("nan")
        print(
            f">>    [lin] holdout grid best {params}  val_rank_IC={mean_ic:.4f} "
            f"(daily_IC_std={std_s:.4f})",
            flush=True,
        )
        return pipe
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        mf = _parse_rf_max_features(args.rf_max_features)
        boot = not args.rf_no_bootstrap
        ms = float(args.rf_max_samples) if boot else None
        rf = RandomForestRegressor(
            n_estimators=int(args.rf_n_estimators),
            max_depth=int(args.rf_max_depth),
            min_samples_leaf=int(args.rf_min_samples_leaf),
            min_samples_split=int(args.rf_min_samples_split),
            max_features=mf,
            max_samples=ms,
            bootstrap=boot,
            n_jobs=int(args.rf_n_jobs),
            random_state=args.rf_random_state,
        )
        rf.fit(train_df[feature_columns], train_df[target_column])
        return rf
    from baseline_mlp import fit_mlp_final
    from sklearn.exceptions import ConvergenceWarning

    hidden = _parse_hidden(args.mlp_hidden)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return fit_mlp_final(
            train_df,
            feature_columns=feature_columns,
            target_column=target_column,
            hidden_layer_sizes=hidden,
            alpha=float(args.mlp_alpha),
            learning_rate_init=float(args.mlp_learning_rate),
            max_iter=int(args.mlp_max_iter),
            random_state=args.mlp_random_state,
            early_stopping=args.mlp_early_stopping,
            tol=float(args.mlp_tol),
            batch_size=args.mlp_batch_size,
            scaler=args.mlp_scaler,
            verbose=False,
        )


def _merge_val_predictions(
    models: list[str],
    val_pred_tables: list[pd.DataFrame],
) -> tuple[pd.DataFrame, list[str], str]:
    merged = val_pred_tables[0].rename(columns={"pred": f"pred_{models[0]}"})
    merged = merged.rename(columns={"y": "y"})
    y_col = "y"
    pred_cols = [f"pred_{models[0]}"]
    for name, vt in zip(models[1:], val_pred_tables[1:]):
        merged = merged.merge(
            vt[["date", "stock_code", "pred"]].rename(columns={"pred": f"pred_{name}"}),
            on=["date", "stock_code"],
            how="inner",
        )
        pred_cols.append(f"pred_{name}")
    return merged, pred_cols, y_col


def _cross_sectional_z(score: pd.Series) -> pd.Series:
    mu = float(score.mean())
    sig = float(score.std())
    if not np.isfinite(sig) or sig < 1e-12:
        return pd.Series(0.0, index=score.index)
    return (score - mu) / sig


def _blended_val_rank_ic(merged: pd.DataFrame, pred_cols: list[str], y_col: str) -> float:
    ics: list[float] = []
    for _, g in merged.groupby("date", sort=False):
        if len(g) < 20:
            continue
        parts: list[np.ndarray] = []
        for c in pred_cols:
            x = g[c].to_numpy(dtype=float)
            s = float(np.std(x))
            if not np.isfinite(s) or s < 1e-12:
                parts.append(np.zeros_like(x, dtype=float))
            else:
                parts.append((x - float(np.mean(x))) / s)
        blend = np.mean(np.column_stack(parts), axis=1)
        rho, _ = spearmanr(g[y_col].to_numpy(), blend)
        if not np.isnan(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else float("nan")


def _blended_val_rank_ic_pct_mean(merged: pd.DataFrame, pred_cols: list[str], y_col: str) -> float:
    """Daily cross-sectional percentile rank average (equal model weights); blend vs ``y`` per date."""
    ics: list[float] = []
    for _, g in merged.groupby("date", sort=False):
        if len(g) < 20:
            continue
        nloc = len(g)
        parts: list[np.ndarray] = []
        for c in pred_cols:
            x = g[c].to_numpy(dtype=float)
            if nloc <= 1:
                parts.append(np.zeros_like(x, dtype=float))
                continue
            rk = pd.Series(x).rank(method="average", ascending=False).to_numpy(dtype=float)
            # best (largest raw pred) rk=1 … map to [0,1] with max at 1.0
            pr = (nloc - rk) / (nloc - 1.0) if nloc > 1 else np.full_like(x, 0.5, dtype=float)
            parts.append(pr)
        blend = np.mean(np.column_stack(parts), axis=1)
        rho, _ = spearmanr(g[y_col].to_numpy(), blend)
        if not np.isnan(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else float("nan")


def _pct_rank_higher_best(s: pd.Series) -> pd.Series:
    """Map raw scores larger=better onto [0,1] linear rank percentile."""
    n = int(s.shape[0])
    if n <= 1:
        return pd.Series(0.5, index=s.index, dtype=float)
    rk = s.rank(method="average", ascending=False)
    out = (n - rk.astype(float)) / (n - 1.0)
    return out


def _blended_fold_ic_dispatcher(
    merged: pd.DataFrame,
    pred_cols: list[str],
    y_col: str,
    blend_method: str,
) -> float:
    if blend_method == "uniform_rank_pct":
        return _blended_val_rank_ic_pct_mean(merged, pred_cols, y_col)
    return _blended_val_rank_ic(merged, pred_cols, y_col)


def _parse_member_metric_values(
    raw: str | None, models: list[str], parser: argparse.ArgumentParser
) -> dict[str, float] | None:
    if raw is None or not str(raw).strip():
        return None
    out: dict[str, float] = {}
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            parser.error(f"--member-metric-values: expected key=value, got {chunk!r}")
        k, v = chunk.split("=", 1)
        k = k.strip().lower()
        try:
            out[k] = float(v.strip())
        except ValueError as e:
            parser.error(f"--member-metric-values: bad float for {chunk!r}: {e}")
    for m in models:
        if m not in out:
            parser.error(f"--member-metric-values missing model {m!r}; have {sorted(out)!r}")
    return out


def _softmax_weights_from_signals(signals: np.ndarray, temperature: float) -> np.ndarray:
    tau = float(temperature)
    if not np.isfinite(tau) or tau <= 0:
        tau = 1.0
    x = np.asarray(signals, dtype=float)
    x = np.nan_to_num(x, nan=-1e18, posinf=-1e18, neginf=-1e18)
    xm = np.max(x)
    ex = np.exp((x - xm) / tau)
    ssum = float(ex.sum())
    if ssum <= 0 or not np.isfinite(ssum):
        return np.full(len(x), 1.0 / len(x), dtype=float)
    return ex / ssum


def _zscore_pred_matrix_by_date(P: np.ndarray, dates: np.ndarray) -> np.ndarray:
    n, m = P.shape
    Z = np.zeros((n, m), dtype=float)
    for d in np.unique(dates):
        mask = dates == d
        block = P[mask]
        for j in range(m):
            col = block[:, j].astype(float, copy=False)
            s = float(np.std(col))
            if not np.isfinite(s) or s < 1e-12:
                Z[mask, j] = 0.0
            else:
                Z[mask, j] = (col - float(np.mean(col))) / s
    return Z


def _zscore_pred_matrix_cross_section(X: np.ndarray) -> np.ndarray:
    """Z-score each column across rows (single prediction date)."""
    n, m = X.shape
    Z = np.zeros((n, m), dtype=float)
    for j in range(m):
        col = X[:, j].astype(float, copy=False)
        s = float(np.std(col))
        if not np.isfinite(s) or s < 1e-12:
            Z[:, j] = 0.0
        else:
            Z[:, j] = (col - float(np.mean(col))) / s
    return Z


def _simplex_weights_mse(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = P.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=float)
    bounds = [(1e-8, 1.0)] * m

    def obj(w: np.ndarray) -> float:
        return float(np.mean((P @ w - y) ** 2))

    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        print(f">> warning: simplex MSE: {res.message}", flush=True)
    w = np.maximum(np.asarray(res.x, dtype=float), 0.0)
    s = float(w.sum())
    return w / s if s > 0 else w0


def _simplex_weights_ic(P: np.ndarray, y: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Nonnegative weights summing to 1 maximizing mean validation rank IC of ``Z @ w``.

    **Multi-start:** ``SLSQP`` from a uniform initializer often stops in one iteration at
    equal weights even when a **strictly better** vertex (single-model) or interior point exists
    on the holdout. We therefore run several softened simplex corners plus Dirichlet draws and
    keep the best feasible solution.
    """
    m = P.shape[1]
    if m <= 1:
        return np.ones(max(m, 1), dtype=float)

    Z = _zscore_pred_matrix_by_date(P, dates)
    w_uniform = np.full(m, 1.0 / m, dtype=float)
    bounds = [(1e-8, 1.0)] * m

    def obj(w: np.ndarray) -> float:
        ic = rank_ic(y, Z @ w, dates)
        if not np.isfinite(ic):
            return 1e9
        return float(-ic)

    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    starting_points: list[np.ndarray] = [w_uniform.copy()]
    eps = 1e-6
    for j in range(m):
        w_corner = np.full(m, eps / max(m - 1, 1), dtype=float)
        w_corner[j] = 1.0 - eps
        starting_points.append(w_corner)

    rng = np.random.default_rng(42)
    for _ in range(5):
        starting_points.append(rng.dirichlet(np.ones(m)).astype(float))

    best_w = w_uniform.copy()
    best_ic = rank_ic(y, Z @ best_w, dates)
    if not np.isfinite(best_ic):
        best_ic = float("-inf")

    any_success = False
    for w0 in starting_points:
        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        if res.success:
            any_success = True
        w = np.maximum(np.asarray(res.x, dtype=float), 0.0)
        s = float(w.sum())
        if s <= 0:
            continue
        w = w / s
        ic_try = rank_ic(y, Z @ w, dates)
        if np.isfinite(ic_try) and ic_try > best_ic:
            best_ic = ic_try
            best_w = w

    if not any_success:
        print(
            ">> warning: simplex IC: all SLSQP runs reported failure; using best IC weights found",
            flush=True,
        )
    if not np.isfinite(best_ic):
        return w_uniform
    return best_w


def _parse_hidden(s: str) -> tuple[int, ...]:
    layers = tuple(int(x.strip()) for x in s.split(",") if x.strip())
    if not layers:
        raise ValueError("--mlp-hidden must list at least one width, e.g. 128,64")
    return layers


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--models",
        default="xgb,lgb,mlp",
        help="Comma-separated: xgb, lgb, mlp, lin, rf (default: %(default)s). "
        "Aliases: xgboost→xgb, lightgbm→lgb, ridge|linear→lin, random_forest|randomforest→rf.",
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument("--as-of", default=None, help="YYYYMMDD; default latest panel date. Non-trading days snap to prior session.")
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument(
        "--portfolio-weight-scheme",
        choices=("linear", "rank_squared", "rank_exp"),
        default="linear",
        help=(
            "Top-K sizing obeys min 30 names and 10 percent cap (same as baseline_xgboost). "
            "'linear' = legacy rank-linear weights; rank_squared boosts top names convexly; "
            "rank_exp uses exp(temp * normalized rank ladder)—see --portfolio-exp-temperature."
        ),
    )
    p.add_argument(
        "--portfolio-exp-temperature",
        type=float,
        default=4.0,
        metavar="T",
        help="rank_exp only: larger puts more mass on the very top ranks (default %(default)s).",
    )
    p.add_argument("--out", default="submission_ensemble_uniform.csv")
    p.add_argument(
        "--blend-method",
        choices=("uniform", "uniform_rank_pct", "perf_softmax_ic", "simplex_mse", "simplex_ic"),
        default="uniform",
        help=(
            "uniform = mean of cross-sectional z-scores; "
            "uniform_rank_pct = mean linear rank pct [0,1]; "
            "perf_softmax_ic = softmax weights from holdout rank IC (--member-metric-values optional); "
            "simplex_mse | simplex_ic = Method 4 simplex blends."
        ),
    )
    p.add_argument(
        "--member-metric-values",
        default=None,
        metavar="KEY=FLOAT,...",
        help=(
            "For perf_softmax_ic: optional overrides per model matching --models names "
            "(e.g. xgb=0.04,lgb=0.03 from walk-forward mean IC); else uses holdout rank IC "
            "from this run."
        ),
    )
    p.add_argument(
        "--ic-weight-temperature",
        type=float,
        default=5.0,
        metavar="TAU",
        help="Sharper softmax when smaller (perf_softmax_ic). Default %(default)s.",
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=8,
        metavar="K",
        help=(
            f"Rolling time-series CV on train_pool (0 or 1 = skip). "
            f"Each fold: val={VAL_DAYS} trading days, embargo={EMBARGO_DAYS} between blocks "
            f"(fold 0 = most recent val window). Prints rank IC per model and z-scored blend; "
            f"submission CSV still uses one final holdout fit. Default: %(default)s."
        ),
    )
    p.add_argument(
        "--feature-preset",
        choices=list_feature_presets(),
        default=None,
        metavar="NAME",
        help="Required at start of argv for features_presets modules.",
    )
    p.add_argument("--xgb-features", default="features_1_nicholai", metavar="MODULE")
    p.add_argument("--lgb-features", default="features_1_nicholai", metavar="MODULE")
    p.add_argument("--mlp-features", default="features_1_nicholai", metavar="MODULE")
    p.add_argument("--lin-features", default="features_1_nicholai", metavar="MODULE")
    p.add_argument("--lin-estimator", choices=("ridge", "elasticnet", "huber"), default="ridge")
    p.add_argument("--lin-scaler", choices=("standard", "robust"), default="standard")
    p.add_argument(
        "--lin-alphas",
        default=None,
        help="Comma-separated α grid; default matches baseline_ridge (estimator-dependent log grid).",
    )
    p.add_argument("--lin-l1-ratios", default="0.5", help="ElasticNet: comma-separated l1_ratio values.")
    p.add_argument(
        "--lin-huber-epsilon",
        default="1.35",
        help="Huber: comma-separated ε grid (ignored for ridge/elasticnet).",
    )
    p.add_argument(
        "--lin-recency-half-life",
        type=float,
        default=0.0,
        help="If >0, decay sample weights (trading days half-life; same as baseline_ridge).",
    )

    p.add_argument("--xgb-n-estimators", type=int, default=400)
    p.add_argument("--xgb-max-depth", type=int, default=5)
    p.add_argument("--xgb-learning-rate", type=float, default=0.05)
    p.add_argument("--xgb-subsample", type=float, default=0.8)
    p.add_argument("--xgb-colsample-bytree", type=float, default=0.8)
    p.add_argument("--xgb-min-child-weight", type=float, default=10.0)
    p.add_argument("--xgb-reg-lambda", type=float, default=1.0)
    p.add_argument("--xgb-reg-alpha", type=float, default=0.0)
    p.add_argument("--xgb-gamma", type=float, default=0.0)
    p.add_argument("--xgb-early-stopping-rounds", type=int, default=30)
    p.add_argument("--xgb-random-state", type=int, default=None)

    p.add_argument("--lgb-boosting-type", default="gbdt")
    p.add_argument("--lgb-n-estimators", type=int, default=400)
    p.add_argument("--lgb-max-depth", type=int, default=5)
    p.add_argument("--lgb-num-leaves", type=int, default=31)
    p.add_argument("--lgb-learning-rate", type=float, default=0.05)
    p.add_argument("--lgb-subsample", type=float, default=0.8)
    p.add_argument("--lgb-subsample-freq", type=int, default=1)
    p.add_argument("--lgb-colsample-bytree", type=float, default=0.8)
    p.add_argument("--lgb-min-child-samples", type=int, default=20)
    p.add_argument("--lgb-min-split-gain", type=float, default=0.0)
    p.add_argument("--lgb-reg-lambda", type=float, default=1.0)
    p.add_argument("--lgb-reg-alpha", type=float, default=0.0)
    p.add_argument("--lgb-max-bin", type=int, default=None)
    p.add_argument("--lgb-early-stopping-rounds", type=int, default=30)
    p.add_argument("--lgb-random-state", type=int, default=None)

    p.add_argument("--mlp-hidden", default="128,64", help="Comma-separated layer widths.")
    p.add_argument("--mlp-alpha", type=float, default=1e-4)
    p.add_argument("--mlp-learning-rate", type=float, default=1e-3)
    p.add_argument("--mlp-max-iter", type=int, default=200)
    p.add_argument("--mlp-batch-size", type=int, default=16384)
    p.add_argument("--mlp-scaler", choices=("standard", "robust"), default="standard")
    p.add_argument("--mlp-early-stopping", action="store_true")
    p.add_argument("--mlp-tol", type=float, default=1e-4)
    p.add_argument("--mlp-random-state", type=int, default=42)

    p.add_argument("--rf-features", default="features_1_nicholai", metavar="MODULE")
    p.add_argument("--rf-n-estimators", type=int, default=600)
    p.add_argument("--rf-max-depth", type=int, default=12)
    p.add_argument("--rf-min-samples-leaf", type=int, default=20)
    p.add_argument("--rf-min-samples-split", type=int, default=2)
    p.add_argument(
        "--rf-max-features",
        type=str,
        default="sqrt",
        help='e.g. sqrt, log2, 0.3, or integer (same convention as baseline_randomforest).',
    )
    p.add_argument(
        "--rf-max-samples",
        type=float,
        default=0.8,
        help="Row fraction per tree when bootstrap=True (baseline_randomforest default 0.8).",
    )
    p.add_argument(
        "--rf-no-bootstrap",
        action="store_true",
        help="Disable bootstrap (sets max_samples=None).",
    )
    p.add_argument("--rf-n-jobs", type=int, default=-1)
    p.add_argument("--rf-random-state", type=int, default=None)

    return p


def run_ensemble(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    raw_models = [x.strip().lower() for x in args.models.split(",") if x.strip()]
    alias = {
        "xgboost": "xgb",
        "lightgbm": "lgb",
        "mlp": "mlp",
        "ridge": "lin",
        "linear": "lin",
        "random_forest": "rf",
        "randomforest": "rf",
    }
    models: list[str] = []
    for m in raw_models:
        key = alias.get(m, m)
        if key not in {"xgb", "lgb", "mlp", "lin", "rf"}:
            parser.error(
                f"Unknown model {m!r}; use xgb, lgb, mlp, lin, rf "
                "(or ridge/linear, random_forest)"
            )
        models.append(key)
    if len(models) != len(set(models)):
        parser.error("--models must list each model at most once")

    metric_override = _parse_member_metric_values(args.member_metric_values, models, parser)

    prices = pd.read_parquet(args.prices)
    prices["date"] = pd.to_datetime(prices["date"])
    index_df = pd.read_parquet(args.index)
    index_df["date"] = pd.to_datetime(index_df["date"])

    feat_module_by_model = {
        "xgb": _module_name(args.xgb_features),
        "lgb": _module_name(args.lgb_features),
        "mlp": _module_name(args.mlp_features),
        "lin": _module_name(args.lin_features),
        "rf": _module_name(args.rf_features),
    }

    fm_ref = feat_module_by_model[models[0]]
    _check_feature_preset(fm_ref, args, parser)
    feat_ref = importlib.import_module(fm_ref)
    panel_ref = _build_feature_panel(feat_ref, prices, index_df)
    trading_dates_ref = np.sort(panel_ref["date"].unique())
    want_as_of = pd.Timestamp(args.as_of) if args.as_of else None
    as_of_effective = _resolve_as_of_effective(want_as_of, trading_dates_ref)

    if args.cv_folds < 0:
        parser.error("--cv-folds must be >= 0")

    if args.cv_folds >= 2 and args.blend_method == "perf_softmax_ic":
        parser.error(
            "`perf_softmax_ic` is only supported with --cv-folds 0 or 1 "
            "(CV fold softmax blend not implemented)."
        )

    if args.cv_folds >= 2:
        need = _min_dates_for_ts_cv(args.cv_folds)
        fm0 = feat_module_by_model[models[0]]
        _check_feature_preset(fm0, args, parser)
        feat0 = importlib.import_module(fm0)
        panel0 = _build_feature_panel(feat0, prices, index_df)
        as_of_ts_cv = as_of_effective
        forward_h0 = int(feat0.FORWARD_HORIZON)
        trading_dates0 = np.sort(panel0["date"].unique())
        as_of_idx0 = int(np.searchsorted(trading_dates0, np.datetime64(as_of_ts_cv)))
        cutoff_idx0 = max(0, as_of_idx0 - forward_h0)
        train_cutoff0 = pd.Timestamp(trading_dates0[cutoff_idx0])
        train_pool0 = feat0.training_frame(panel0, max_date=train_cutoff0)
        all_dates_ref = np.sort(train_pool0["date"].unique())
        if len(all_dates_ref) < need:
            parser.error(
                f"--cv-folds {args.cv_folds} needs at least {need} train_pool trading days "
                f"(got {len(all_dates_ref)})."
            )
        print(
            f">> Time-series CV: {args.cv_folds} folds (val={VAL_DAYS}d, embargo={EMBARGO_DAYS}d "
            f"between blocks). Printed fold 1/{args.cv_folds} = most recent val window "
            f"(``baseline_mlp`` fold index 0). Reference calendar: {fm0} "
            f"({len(all_dates_ref)} train_pool days).",
            flush=True,
        )
        blend_fold_ics: list[float] = []
        member_fold_ics: dict[str, list[float]] = {m: [] for m in models}
        for fold_i in range(args.cv_folds):
            n_d = len(all_dates_ref)
            start_i, end_i, train_end_excl = _ts_cv_fold_bounds(
                n_d, fold_i, val_days=VAL_DAYS, embargo_days=EMBARGO_DAYS
            )
            if start_i < 0 or train_end_excl < MIN_TRAIN_DATES:
                parser.error(
                    f"CV fold {fold_i}: insufficient history for {args.cv_folds} folds "
                    f"(need >= {need} train_pool days)"
                )
            train_date_keys = all_dates_ref[:train_end_excl]
            val_date_keys = all_dates_ref[start_i:end_i]
            fold_val_tables: list[pd.DataFrame] = []
            fold_ic_msg: list[str] = []
            for name in models:
                fm = feat_module_by_model[name]
                _check_feature_preset(fm, args, parser)
                feat = importlib.import_module(fm)
                feature_columns = list(feat.FEATURE_COLUMNS)
                target_column = feat.TARGET_COLUMN
                forward_h = int(feat.FORWARD_HORIZON)
                training_frame = feat.training_frame
                panel = _build_feature_panel(feat, prices, index_df)
                trading_dates = np.sort(panel["date"].unique())
                as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts_cv)))
                cutoff_idx = max(0, as_of_idx - forward_h)
                train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
                train_pool_m = training_frame(panel, max_date=train_cutoff)
                train_df_m = train_pool_m[train_pool_m["date"].isin(train_date_keys)]
                val_df_m = train_pool_m[train_pool_m["date"].isin(val_date_keys)]
                if train_df_m.empty or val_df_m.empty:
                    raise RuntimeError(
                        f"CV fold {fold_i} {name}: empty train ({len(train_df_m)}) "
                        f"or val ({len(val_df_m)})"
                    )
                model_cv = _fit_member_model(
                    name, train_df_m, val_df_m, args, feature_columns, target_column
                )
                val_p = model_cv.predict(val_df_m[feature_columns])
                ic_m = rank_ic(
                    val_df_m[target_column].to_numpy(),
                    val_p,
                    val_df_m["date"].to_numpy(),
                )
                member_fold_ics[name].append(ic_m)
                fold_ic_msg.append(f"{name}={ic_m:.4f}")
                vtbl = val_df_m[["date", "stock_code", target_column]].copy()
                vtbl["pred"] = val_p
                vtbl.rename(columns={target_column: "y"}, inplace=True)
                fold_val_tables.append(vtbl)
            merged_cv, pred_cols_cv, y_col_cv = _merge_val_predictions(models, fold_val_tables)
            b_ic = _blended_fold_ic_dispatcher(merged_cv, pred_cols_cv, y_col_cv, args.blend_method)
            blend_fold_ics.append(b_ic)
            v0 = pd.Timestamp(val_date_keys[0]).date()
            v1 = pd.Timestamp(val_date_keys[-1]).date()
            print(
                f"   CV fold {fold_i + 1}/{args.cv_folds} (val {v0} … {v1})  "
                f"{'  '.join(fold_ic_msg)}  blend={b_ic:.4f}",
                flush=True,
            )
        arr_b = np.asarray(blend_fold_ics, dtype=float)
        b_mean = float(np.mean(arr_b))
        b_std = float(np.std(arr_b, ddof=1)) if arr_b.size > 1 else 0.0
        print(
            f">> CV blend rank IC: mean={b_mean:.4f}  std={b_std:.4f}  (n_folds={args.cv_folds})",
            flush=True,
        )
        for m in models:
            arr = np.asarray(member_fold_ics[m], dtype=float)
            m_mean = float(np.mean(arr))
            m_std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            print(f"   [{m}] CV rank IC: mean={m_mean:.4f}  std={m_std:.4f}", flush=True)
        print(">> Final fit (submission holdout)", flush=True)
    elif args.cv_folds == 1:
        print(">> --cv-folds 1: skipping CV (use 0 or >= 2)", flush=True)

    val_pred_tables: list[pd.DataFrame] = []
    pred_scores: dict[str, pd.Series] = {}
    member_holdout_ics: dict[str, float] = {}

    for name in models:
        fm = feat_module_by_model[name]

        _check_feature_preset(fm, args, parser)

        try:
            feat = importlib.import_module(fm)
        except ImportError as e:
            raise SystemExit(f"Cannot import features module {fm!r}: {e}") from e

        feature_columns = list(feat.FEATURE_COLUMNS)
        target_column = feat.TARGET_COLUMN
        forward_h = int(feat.FORWARD_HORIZON)
        training_frame = feat.training_frame
        prediction_frame = feat.prediction_frame

        print(f">> [{name}] features module={fm} ({len(feature_columns)} cols)", flush=True)
        panel = _build_feature_panel(feat, prices, index_df)
        as_of_ts = as_of_effective
        trading_dates = np.sort(panel["date"].unique())
        as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
        cutoff_idx = max(0, as_of_idx - forward_h)
        train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
        train_pool = training_frame(panel, max_date=train_cutoff)

        train_df, val_df, train_end, val_start = _holdout_split(train_pool)
        print(
            f"   train ≤ {train_end.date()}  val {val_start.date()}…  "
            f"rows train={len(train_df):,} val={len(val_df):,}",
            flush=True,
        )

        model = _fit_member_model(name, train_df, val_df, args, feature_columns, target_column)
        val_p = model.predict(val_df[feature_columns])

        ic = rank_ic(val_df[target_column].to_numpy(), val_p, val_df["date"].to_numpy())
        print(f"   [{name}] holdout rank IC: {ic:.4f}", flush=True)
        member_holdout_ics[name] = float(ic)

        vtbl = val_df[["date", "stock_code", target_column]].copy()
        vtbl["pred"] = val_p
        vtbl.rename(columns={target_column: "y"}, inplace=True)
        val_pred_tables.append(vtbl)

        pred_df = prediction_frame(panel, as_of=as_of_effective)
        if pred_df.empty:
            raise RuntimeError(
                f"[{name}] No prediction rows for as_of={as_of_effective.date()} "
                f"(requested {args.as_of!r})"
            )
        scores_pred = pd.Series(
            model.predict(pred_df[feature_columns]),
            index=pred_df["stock_code"].astype(str),
            name=name,
        )
        pred_scores[name] = scores_pred

    merged_val, pred_cols, y_col = _merge_val_predictions(models, val_pred_tables)

    P_val = merged_val[pred_cols].to_numpy(dtype=float)
    y_val = merged_val[y_col].to_numpy(dtype=float)
    dates_val = merged_val["date"].to_numpy()

    simplex_w: np.ndarray | None = None
    perf_softmax_w: np.ndarray | None = None
    blend_ic: float = float("nan")

    if args.blend_method == "uniform":
        blend_ic = _blended_val_rank_ic(merged_val, pred_cols, y_col)
        print(
            f">> Blended holdout rank IC (Method 1 uniform z-score): {blend_ic:.4f}",
            flush=True,
        )
    elif args.blend_method == "uniform_rank_pct":
        blend_ic = _blended_val_rank_ic_pct_mean(merged_val, pred_cols, y_col)
        print(
            f">> Blended holdout rank IC (uniform rank pct [0,1] mean): {blend_ic:.4f}",
            flush=True,
        )
    elif args.blend_method == "perf_softmax_ic":
        signals = np.array(
            [float(metric_override[m]) for m in models]
            if metric_override is not None
            else [member_holdout_ics[m] for m in models],
            dtype=float,
        )
        src = "WF override --member-metric-values" if metric_override else "holdout rank IC"
        perf_softmax_w = _softmax_weights_from_signals(signals, args.ic_weight_temperature)
        blend_val_hold = P_val @ perf_softmax_w
        blend_ic = rank_ic(y_val, blend_val_hold, dates_val)
        w_msg = ", ".join(f"{m}:{perf_softmax_w[i]:.4f}" for i, m in enumerate(models))
        sig_msg = ", ".join(f"{m}:{signals[i]:.4g}" for i, m in enumerate(models))
        print(
            f">> perf_softmax_ic holdout ({src} signals): blend rank_IC={blend_ic:.4f}  tau={args.ic_weight_temperature:g}  "
            f"w={{{w_msg}}}  signals={sig_msg}",
            flush=True,
        )
    elif args.blend_method == "simplex_mse":
        simplex_w = _simplex_weights_mse(P_val, y_val)
        blend_val = P_val @ simplex_w
        blend_ic = rank_ic(y_val, blend_val, dates_val)
        mse_v = float(np.mean((blend_val - y_val) ** 2))
        print(
            f">> Method 3a (simplex MSE) holdout: MSE={mse_v:.6g}  rank_IC={blend_ic:.4f}  "
            f"w={{{', '.join(f'{m}:{simplex_w[i]:.4f}' for i, m in enumerate(models))}}}",
            flush=True,
        )
    else:
        simplex_w = _simplex_weights_ic(P_val, y_val, dates_val)
        Z_val = _zscore_pred_matrix_by_date(P_val, dates_val)
        blend_val = Z_val @ simplex_w
        blend_ic = rank_ic(y_val, blend_val, dates_val)
        print(
            f">> Method 3b (simplex rank IC) holdout: rank_IC={blend_ic:.4f}  "
            f"w={{{', '.join(f'{m}:{simplex_w[i]:.4f}' for i, m in enumerate(models))}}}",
            flush=True,
        )

    score_df = pd.concat(pred_scores.values(), axis=1, keys=pred_scores.keys())
    score_df = score_df.dropna(how="any")
    if len(score_df) < 30:
        raise RuntimeError(
            f"After intersecting prediction universes across models, only {len(score_df)} names "
            "(need ≥ 30). Check as-of / missing features per module."
        )

    X_pred = score_df[models].to_numpy(dtype=float)

    if args.blend_method == "uniform":
        z_parts = [_cross_sectional_z(score_df[c]) for c in models]
        blend = pd.concat(z_parts, axis=1).mean(axis=1)
    elif args.blend_method == "uniform_rank_pct":
        r_parts = [_pct_rank_higher_best(score_df[c]) for c in models]
        blend = pd.concat(r_parts, axis=1).mean(axis=1)
    elif args.blend_method == "perf_softmax_ic":
        assert perf_softmax_w is not None
        blend = pd.Series(score_df.loc[:, models].to_numpy(dtype=float) @ perf_softmax_w, index=score_df.index, name="blend")
    elif args.blend_method == "simplex_mse":
        assert simplex_w is not None
        blend = pd.Series(X_pred @ simplex_w, index=score_df.index, name="blend")
    else:
        assert simplex_w is not None
        Zp = _zscore_pred_matrix_cross_section(X_pred)
        blend = pd.Series(Zp @ simplex_w, index=score_df.index, name="blend")

    blend.name = "blend"

    weights = build_portfolio(
        blend,
        top_k=args.top_k,
        weight_scheme=args.portfolio_weight_scheme,
        exp_temperature=float(args.portfolio_exp_temperature),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"stock_code": weights.index, "weight": weights.values})
    out.to_csv(out_path, index=False)
    print(
        f">> Wrote {len(out)} names to {out_path}  "
        f"(pred universe intersection: {len(score_df)} names)",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_ensemble(args, parser)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    main()
