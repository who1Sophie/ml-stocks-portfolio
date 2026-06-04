"""
MLP (DNN) baseline for the CSI500 stock-selection competition.

Implements the doc’s “DNN (MLP on tabular)” path: a feedforward net on the same
factor-style features as the tree baseline, with scaled inputs and time-aware
train/validation + embargo (aligned with baseline_xgboost.py).

* Optional time-series **CV** (``--cv-folds``): after the hyperparameter sweep, optionally
  retrains one model per fold with the **chosen** hyperparameters and reports rank IC
  mean/std (same layout as ``tune_bsl_xgboost.py``).

* **Hyperparameter sweep** (default, unless ``--no-hparam-sweep``): every grid point is
  scored on ``--hparam-cv-folds`` consecutive validation windows (`VAL_DAYS` each, with
  embargo; default 8). The winner maximizes **mean** fold rank IC; ties break on **lower**
  std of fold ICs.

Training notes
--------------
* sklearn’s ``MLPRegressor`` is CPU-heavy on large panels. Use ``--max-train-days``
  to tune on a recent window, then **refit** on the full pre-embargo train window
  (default ``--refit-full``).
* Optional ``--scaler robust`` helps heavy-tailed return/volume features.

* Run logs (default): ``logs/mlp_train/<YYYYMMDD_HHMMSS>.log`` — same idea as ``logs/train/`` for XGBoost; ``--no-log-file`` skips writing.

* Pick the feature implementation with ``--features`` / ``--features-module``: an importable
  Python module name (e.g. ``features_orig``, ``features_1``, ``features``, ``features_presets``).
  Index parquet is loaded only if that module's ``build_features`` accepts a second argument.

Usage
-----
  python baseline_mlp.py --out submissions/mlp_week1.csv
  python baseline_mlp.py --hidden-spec 64 --hidden-spec 128,64 --hidden-spec 256,128
  python baseline_mlp.py --hidden "64;128,64;256,128"
  python baseline_mlp.py --max-train-days 378 --max-iter 150 --alphas 1e-5,1e-4,1e-3
  python baseline_mlp.py --hidden 256,128 --scaler robust --verbose
  python baseline_mlp.py --no-hparam-sweep --alphas 3e-4 --hidden 128,64
  python baseline_mlp.py --features features_1 --hparam-cv-folds 8 \\
      --hidden '128,64;256,128' --alphas 1e-4,3e-4,1e-3 --learning-rate-init 1e-3,3e-3 --cv-folds 8
  python baseline_mlp.py --cv-folds 8 --as-of 20260421
  python baseline_mlp.py --alphas 1e-4,3e-4 --learning-rate-init 1e-3,3e-3 --as-of 20260430
"""
from __future__ import annotations

import argparse
import copy
import datetime
import importlib
import inspect
import re
import sys
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

FEATURE_MODULE_DEFAULT = "features_1"
# Shown in --help; any importable module on PYTHONPATH is allowed.
FEATURE_MODULE_EXAMPLES = ("features_orig", "features_1", "features", "features_presets")

DATA_DIR = Path(__file__).parent / "data"
VAL_DAYS = 10
EMBARGO_DAYS = 5
MIN_TRAIN_DATES = 20  # minimum trading days in the train slice of a CV fold (matches tune_bsl_xgboost)
DEFAULT_HPARAM_CV_FOLDS = 8  # validation windows used when sweeping hidden/α/lr/max_iter
MIN_STOCKS = 30
MAX_WEIGHT = 0.10
DEFAULT_TOP_K = 50
LOG_ROOT = Path(__file__).parent / "logs" / "mlp_train"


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

ScalerName = Literal["standard", "robust"]


def _build_feature_panel(feat: ModuleType, prices: pd.DataFrame, index_path: str) -> pd.DataFrame:
    """Invoke ``feat.build_features`` with ``(prices)`` or ``(prices, index)`` as required."""
    bf = feat.build_features
    n_params = len(inspect.signature(bf).parameters)
    if n_params == 1:
        return bf(prices)
    index_df = pd.read_parquet(index_path)
    print(f"Loading {index_path}: {len(index_df):,} rows", flush=True)
    return bf(prices, index_df)


def parse_hidden_arg(s: str) -> list[tuple[int, ...]]:
    """Parse one `--hidden` string into one or more architecture specs.

    - **One** network: comma-separated layer widths, e.g. ``128`` or ``128,64``.
    - **Several** networks in one string (like a grid): separate with ``|`` **or** ``;``.
      Example: ``64;128,64;256,128`` — each segment is one candidate; the best pair
      (*hidden*, *alpha*) is chosen by validation mean rank IC.

    Commas inside a segment are always "layers of this net", not separate candidates.
    """
    raw = (s or "").strip()
    if not raw:
        raise ValueError("--hidden cannot be empty")
    if re.search(r"[|;]", raw):
        chunks = [c.strip() for c in re.split(r"[|;]", raw) if c.strip()]
    else:
        chunks = [raw]
    if not chunks:
        raise ValueError("--hidden must specify at least one architecture")
    out: list[tuple[int, ...]] = []
    for ch in chunks:
        layers = tuple(int(x.strip()) for x in ch.split(",") if x.strip())
        if not layers:
            raise ValueError(f"Invalid --hidden segment {ch!r} (need at least one width)")
        if any(w <= 0 for w in layers):
            raise ValueError(f"Hidden layer widths must be positive in {layers!r}")
        out.append(layers)
    return out


def _hidden_label(h: tuple[int, ...]) -> str:
    return ",".join(str(x) for x in h)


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


def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One CV fold: train / embargo / val (fold 0 = most recent val block)."""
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


def run_mlp_time_series_cv(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    n_folds: int,
    max_train_days: int,
    *,
    feature_columns: list[str],
    target_column: str,
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int,
    scaler: ScalerName,
    verbose: bool,
) -> list[float]:
    """Fit one MLP per fold (same hyperparameters); return rank IC on each val window."""
    need = _min_dates_for_ts_cv(n_folds)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs at least {need} trading days in train_pool "
            f"for {n_folds} folds (got {len(all_dates)})."
        )
    ics: list[float] = []
    for i in range(n_folds):
        tr, va = time_series_cv_split(train_pool, all_dates, i, n_folds)
        if max_train_days > 0:
            if max_train_days < 30:
                raise ValueError("--max-train-days must be 0 (all) or >= 30")
            tr = _restrict_to_last_trading_days(tr, max_train_days)
        if va.empty:
            raise RuntimeError(f"CV fold {i}: empty validation slice")
        pipe = fit_mlp_final(
            tr,
            feature_columns=feature_columns,
            target_column=target_column,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=early_stopping,
            tol=tol,
            batch_size=batch_size,
            scaler=scaler,
            verbose=verbose and i == 0,
        )
        pred = pipe.predict(va[feature_columns])
        ic = rank_ic(va[target_column].to_numpy(), pred, va["date"].to_numpy())
        ics.append(ic)
        v0, v1 = va["date"].min().date(), va["date"].max().date()
        print(f"   CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}", flush=True)
    return ics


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


def _restrict_to_last_trading_days(df: pd.DataFrame, n_days: int) -> pd.DataFrame:
    uniq = np.sort(df["date"].unique())
    if len(uniq) <= n_days:
        return df
    keep = set(uniq[-n_days:])
    return df[df["date"].isin(keep)]


def _make_pipeline(
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int | str,
    scaler: ScalerName,
    verbose: bool,
) -> Pipeline:
    if scaler == "robust":
        pre = RobustScaler(with_centering=True, with_scaling=True, quantile_range=(5.0, 95.0))
    else:
        pre = StandardScaler()
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate="adaptive",
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        shuffle=True,
        random_state=random_state,
        tol=tol,
        early_stopping=early_stopping,
        validation_fraction=0.1 if early_stopping else 0.0,
        n_iter_no_change=20,
        verbose=verbose,
    )
    return Pipeline([("scaler", pre), ("mlp", mlp)])


def fit_mlp_select_hyperparams(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str,
    hidden_specs: list[tuple[int, ...]],
    alphas: np.ndarray,
    learning_rate_inits: np.ndarray,
    max_iters: np.ndarray,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int | str,
    scaler: ScalerName,
    verbose: bool,
) -> tuple[tuple[int, ...], float, float, int, float, int, Pipeline]:
    """Tune (hidden, alpha, learning_rate_init, max_iter) by validation mean rank IC.

    Returns
    -------
    best_hidden : tuple[int, ...]
    best_alpha : float
    best_learning_rate_init : float
    best_max_iter : int
    val_ic_mean : float
    best_n_iter : int
    best_fitted_pipeline : Pipeline
    """
    X_tr = train_df[feature_columns]
    y_tr = train_df[target_column]
    X_va = val_df[feature_columns]
    y_va = val_df[target_column].to_numpy()
    dates_va = val_df["date"].to_numpy()

    best_ic = float("-inf")
    best_alpha = float(alphas[0])
    best_lr = float(learning_rate_inits[0])
    best_max_iter = int(max_iters[0])
    best_hidden = hidden_specs[0]
    best_n_iter = 0
    best_pipe: Pipeline | None = None

    for hi, hidden_layer_sizes in enumerate(hidden_specs):
        hlab = _hidden_label(hidden_layer_sizes)
        for ai, alpha in enumerate(alphas):
            for li, lr in enumerate(learning_rate_inits):
                lr_f = float(lr)
                for mi, cap in enumerate(max_iters):
                    max_iter = int(cap)
                    pipe = _make_pipeline(
                        hidden_layer_sizes,
                        float(alpha),
                        lr_f,
                        max_iter,
                        random_state,
                        early_stopping,
                        tol,
                        batch_size,
                        scaler,
                        verbose and hi == 0 and ai == 0 and li == 0 and mi == 0,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        pipe.fit(X_tr, y_tr)
                    pred = pipe.predict(X_va)
                    ic = rank_ic(y_va, pred, dates_va)
                    mlp: MLPRegressor = pipe.named_steps["mlp"]
                    n_it = int(mlp.n_iter_)
                    print(
                        f"   hidden=({hlab})  alpha={float(alpha):.2g}  lr={lr_f:g}  "
                        f"max_iter={max_iter}  val_rank_IC={ic:.4f}  n_iter_={n_it}",
                        flush=True,
                    )
                    if ic > best_ic:
                        best_ic = ic
                        best_alpha = float(alpha)
                        best_lr = lr_f
                        best_max_iter = max_iter
                        best_n_iter = n_it
                        best_hidden = hidden_layer_sizes
                        best_pipe = copy.deepcopy(pipe)

    assert best_pipe is not None
    return best_hidden, best_alpha, best_lr, best_max_iter, best_ic, best_n_iter, best_pipe


def fit_mlp_select_hyperparams_cv_mean(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    n_cv_folds: int,
    max_train_days: int,
    train_df_tune: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str,
    hidden_specs: list[tuple[int, ...]],
    alphas: np.ndarray,
    learning_rate_inits: np.ndarray,
    max_iters: np.ndarray,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int | str,
    scaler: ScalerName,
    verbose: bool,
) -> tuple[tuple[int, ...], float, float, int, float, float, int, list[float], Pipeline]:
    """Pick hyperparameters by **K-fold** time-series CV on rank IC.

    Each candidate is scored on the mean and std of fold-wise validation rank ICs (each fold:
    fit on ``max_train_days``-truncated train slice, evaluate on that fold's val window).

    Winner: **maximize** mean fold IC; **break ties** by **minimizing** std (lower IC variance).

    Returns the best tuple plus ``tune_best_pipe`` refit on ``train_df_tune`` with winners.
    """
    need = _min_dates_for_ts_cv(n_cv_folds)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Hyperparameter CV ({n_cv_folds} val windows) needs at least {need} trading days "
            f"in train_pool (got {len(all_dates)})."
        )

    best_key: tuple[float, float] | None = None
    best_mean = float("nan")
    best_std = float("nan")
    best_alpha = float(alphas[0])
    best_lr = float(learning_rate_inits[0])
    best_max_iter = int(max_iters[0])
    best_hidden = hidden_specs[0]
    best_fold_ics: list[float] = []

    for hi, hidden_layer_sizes in enumerate(hidden_specs):
        hlab = _hidden_label(hidden_layer_sizes)
        for ai, alpha in enumerate(alphas):
            for li, lr in enumerate(learning_rate_inits):
                lr_f = float(lr)
                for mi, cap in enumerate(max_iters):
                    max_iter = int(cap)
                    fold_ics: list[float] = []
                    for fold_i in range(n_cv_folds):
                        tr, va = time_series_cv_split(
                            train_pool, all_dates, fold_i, n_cv_folds
                        )
                        if max_train_days > 0:
                            tr = _restrict_to_last_trading_days(tr, max_train_days)
                        if va.empty or tr.empty:
                            raise RuntimeError(
                                f"hparam CV fold {fold_i}: empty train or val slice"
                            )
                        pipe = fit_mlp_final(
                            tr,
                            feature_columns=feature_columns,
                            target_column=target_column,
                            hidden_layer_sizes=hidden_layer_sizes,
                            alpha=float(alpha),
                            learning_rate_init=lr_f,
                            max_iter=max_iter,
                            random_state=random_state,
                            early_stopping=early_stopping,
                            tol=tol,
                            batch_size=batch_size,
                            scaler=scaler,
                            verbose=verbose and hi == 0 and ai == 0 and li == 0 and mi == 0 and fold_i == 0,
                        )
                        pred = pipe.predict(va[feature_columns])
                        ic = rank_ic(
                            va[target_column].to_numpy(),
                            pred,
                            va["date"].to_numpy(),
                        )
                        fold_ics.append(ic)
                    mean_ic = float(np.mean(fold_ics))
                    std_ic = float(np.std(fold_ics))
                    print(
                        f"   hidden=({hlab})  alpha={float(alpha):.2g}  lr={lr_f:g}  "
                        f"max_iter={max_iter}  mean_CV_rank_IC={mean_ic:.4f}  std={std_ic:.4f}  "
                        f"folds=[{', '.join(f'{x:.4f}' for x in fold_ics)}]",
                        flush=True,
                    )
                    # Lexicographic: higher mean IC first; if equal mean, prefer lower std (hence -std_ic).
                    cand_key = (mean_ic, -std_ic)
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_mean = mean_ic
                        best_std = std_ic
                        best_alpha = float(alpha)
                        best_lr = lr_f
                        best_max_iter = max_iter
                        best_hidden = hidden_layer_sizes
                        best_fold_ics = list(fold_ics)

    tune_best_pipe = fit_mlp_final(
        train_df_tune,
        feature_columns=feature_columns,
        target_column=target_column,
        hidden_layer_sizes=best_hidden,
        alpha=best_alpha,
        learning_rate_init=best_lr,
        max_iter=best_max_iter,
        random_state=random_state,
        early_stopping=early_stopping,
        tol=tol,
        batch_size=batch_size,
        scaler=scaler,
        verbose=verbose,
    )
    mlp_win: MLPRegressor = tune_best_pipe.named_steps["mlp"]
    best_n_iter = int(mlp_win.n_iter_)
    return (
        best_hidden,
        best_alpha,
        best_lr,
        best_max_iter,
        best_mean,
        best_std,
        best_n_iter,
        best_fold_ics,
        tune_best_pipe,
    )


def fit_mlp_final(
    train_df: pd.DataFrame,
    *,
    feature_columns: list[str],
    target_column: str,
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int | str,
    scaler: ScalerName,
    verbose: bool,
) -> Pipeline:
    pipe = _make_pipeline(
        hidden_layer_sizes,
        alpha,
        learning_rate_init,
        max_iter,
        random_state,
        early_stopping,
        tol,
        batch_size,
        scaler,
        verbose,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(train_df[feature_columns], train_df[target_column])
    return pipe


def main() -> None:
    p = argparse.ArgumentParser(description="MLP (DNN) baseline on tabular features.")
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument(
        "--index",
        default=str(DATA_DIR / "index.parquet"),
        help="Benchmark parquet; only read if --features / --features-module build_features(prices, index).",
    )
    p.add_argument("--as-of", default=None)
    p.add_argument(
        "--features-module",
        "--features",
        dest="features_module",
        default=FEATURE_MODULE_DEFAULT,
        metavar="MODULE",
        help=(
            "Importable Python module with FEATURE_COLUMNS, build_features, training_frame, "
            "prediction_frame. Examples: "
            + ", ".join(FEATURE_MODULE_EXAMPLES)
            + " (default: %(default)s)."
        ),
    )
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--out", default="submission_mlp.csv")
    p.add_argument(
        "--hidden",
        default="128,64",
        metavar="LAYERS",
        help=(
            "Default when no --hidden-spec is used. One net: comma-separated widths "
            "(128 or 128,64). Multiple nets in one flag: separate with ; or |, e.g. "
            "'64;128,64;256,128'. Same validation IC sweep as --alphas."
        ),
    )
    p.add_argument(
        "--hidden-spec",
        dest="hidden_specs_argv",
        action="append",
        metavar="LAYERS",
        help=(
            "One architecture (comma-separated layer sizes). Repeat this flag to "
            "add more candidates, e.g. --hidden-spec 64 --hidden-spec 128,64 --hidden-spec 256,128. "
            "If given at least once, --hidden is ignored."
        ),
    )
    p.add_argument(
        "--alphas",
        default=None,
        help="Comma-separated L2 (alpha) grid; default: 1e-5,3e-5,1e-4,3e-4,1e-3",
    )
    p.add_argument(
        "--learning-rate-init",
        default="1e-3",
        metavar="LR",
        help=(
            "Adam learning_rate_init; one value or comma-separated grid "
            "(e.g. 3e-4,1e-3,3e-3), swept like --alphas."
        ),
    )
    p.add_argument(
        "--max-iter",
        default="200",
        metavar="N",
        help=(
            "Sklearn MLPRegressor max_iter cap; one value or comma-separated grid "
            "(e.g. 100,200,400), swept with hidden/alpha/lr."
        ),
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Minibatch size for Adam (larger often faster on CPU)",
    )
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument(
        "--early-stopping",
        action="store_true",
        help="Sklearn hold-out early stopping inside train (extra cost; usually off)",
    )
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument(
        "--hparam-cv-folds",
        type=int,
        default=DEFAULT_HPARAM_CV_FOLDS,
        metavar="K",
        help=(
            "Number of time-series validation windows used **during** the hyperparameter grid "
            f"search (default: {DEFAULT_HPARAM_CV_FOLDS}). Ignored with --no-hparam-sweep. "
            f"Geometry: VAL_DAYS={VAL_DAYS}, EMBARGO_DAYS={EMBARGO_DAYS}."
        ),
    )
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help=(
            "Time-series CV folds on the train_pool tail after tuning (0 = skip). "
            "If >= 2, retrains one model per fold with the chosen (hidden, alpha, lr, max_iter) "
            "and prints rank IC per fold plus mean/std. "
            f"Skipped when equal to --hparam-cv-folds (same geometry already evaluated in sweep). "
            f"Uses VAL_DAYS={VAL_DAYS}, EMBARGO_DAYS={EMBARGO_DAYS}."
        ),
    )
    p.add_argument(
        "--max-train-days",
        type=int,
        default=504,
        help="Last N trading days of the train split for **hyperparameter scoring** only. "
        "Use 0 for all days (slower). Default 504 (~2y).",
    )
    p.add_argument(
        "--no-hparam-sweep",
        action="store_true",
        help=(
            "Use only the first entry from each of --hidden / --hidden-spec, --alphas, "
            "--learning-rate-init, and --max-iter (no validation sweep to pick among them). "
            "Each run still retrains on that run's training window; roll-score then uses the "
            "same hyperparameters for every as-of."
        ),
    )
    p.add_argument(
        "--refit-full",
        dest="refit_full",
        action="store_true",
        help="After picking alpha, refit on the full pre-embargo train window (default: on).",
    )
    p.add_argument(
        "--no-refit-full",
        dest="refit_full",
        action="store_false",
        help="Keep the model trained only on the tuning window (no full-window refit).",
    )
    p.add_argument(
        "--scaler",
        choices=("standard", "robust"),
        default="standard",
        help="Feature scaling before MLP (robust uses 5–95 pct. quantile range).",
    )
    p.add_argument("--verbose", action="store_true", help="MLP per-epoch verbosity on final fit")
    p.add_argument(
        "--log-dir",
        default=None,
        metavar="DIR",
        help="Write timestamped run logs under this directory (default: logs/mlp_train next to this script).",
    )
    p.add_argument(
        "--no-log-file",
        action="store_true",
        help="Do not create a .log file; print to terminal only.",
    )
    p.set_defaults(refit_full=True)
    args = p.parse_args()

    log_path: Path | None = None
    if not args.no_log_file:
        base = Path(args.log_dir) if args.log_dir else LOG_ROOT
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = base / f"{ts}.log"

    ctx = _tee_stdio_to_file(log_path) if log_path is not None else nullcontext()
    with ctx:
        try:
            feat = importlib.import_module(args.features_module)
        except ImportError as e:
            raise SystemExit(
                f"Cannot import features module {args.features_module!r}: {e}\n"
                "Pass a module name without .py (e.g. features_1), run from the repo root, "
                "or set PYTHONPATH."
            ) from e
        _main_run(args, feat)


def _main_run(args: argparse.Namespace, feat: ModuleType) -> None:
    if args.hidden_specs_argv:
        hidden_specs: list[tuple[int, ...]] = []
        for fragment in args.hidden_specs_argv:
            hidden_specs.extend(parse_hidden_arg(fragment))
    else:
        hidden_specs = parse_hidden_arg(args.hidden)

    if args.alphas:
        alphas = np.array([float(x) for x in args.alphas.split(",") if x.strip()])
    else:
        alphas = np.array([1e-5, 3e-5, 1e-4, 3e-4, 1e-3])

    lr_str = str(args.learning_rate_init).strip()
    learning_rate_inits = np.array([float(x) for x in lr_str.split(",") if x.strip()])
    if learning_rate_inits.size == 0:
        raise ValueError("--learning-rate-init must list at least one positive float")
    if np.any(learning_rate_inits <= 0):
        raise ValueError("--learning-rate-init values must be positive")

    max_iter_str = str(args.max_iter).strip()
    max_iters = np.array([int(x) for x in max_iter_str.split(",") if x.strip()])
    if max_iters.size == 0:
        raise ValueError("--max-iter must list at least one positive integer")
    if np.any(max_iters < 1):
        raise ValueError("--max-iter values must be >= 1")

    if args.no_hparam_sweep:
        if (
            len(hidden_specs) > 1
            or len(alphas) > 1
            or len(learning_rate_inits) > 1
            or len(max_iters) > 1
        ):
            print(
                ">> --no-hparam-sweep: using first hidden / alpha / lr / max_iter only "
                "(ignoring extra grid values).",
                flush=True,
            )
        hidden_specs = [hidden_specs[0]]
        alphas = np.array([float(alphas[0])])
        learning_rate_inits = np.array([float(learning_rate_inits[0])])
        max_iters = np.array([int(max_iters[0])])

    prices = pd.read_parquet(args.prices)
    print(f"Loading {args.prices}: {len(prices):,} rows", flush=True)
    print(f"Features module: {args.features_module}", flush=True)

    panel = _build_feature_panel(feat, prices, args.index)
    feature_columns: list[str] = list(feat.FEATURE_COLUMNS)
    target_column: str = feat.TARGET_COLUMN
    forward_h: int = int(feat.FORWARD_HORIZON)
    as_of_ts = pd.Timestamp(args.as_of) if args.as_of else panel["date"].max()
    as_of_ts = as_of_ts.normalize()
    trading_dates = np.sort(panel["date"].unique())
    td_set = set(pd.to_datetime(trading_dates).normalize())
    if as_of_ts not in td_set:
        dmin = pd.Timestamp(trading_dates.min()).normalize().date()
        dmax = pd.Timestamp(trading_dates.max()).normalize().date()
        raise RuntimeError(
            f"--as-of {as_of_ts.date()} is not a trading day in the feature panel "
            f"(available {dmin} … {dmax}). Update data or pick a date in range."
        )
    as_of_idx = int(np.searchsorted(trading_dates, np.datetime64(as_of_ts)))
    if as_of_idx >= len(trading_dates) or pd.Timestamp(trading_dates[as_of_idx]).normalize() != as_of_ts:
        raise RuntimeError(f"Internal error resolving --as-of {as_of_ts.date()} in trading_dates.")
    cutoff_idx = max(0, as_of_idx - forward_h)
    train_cutoff = pd.Timestamp(trading_dates[cutoff_idx])
    print(
        f"as-of (prediction date): {as_of_ts.date()}  |  latest date used for labels: "
        f"{train_cutoff.date()} ({forward_h} sessions before as-of)",
        flush=True,
    )
    train_pool = feat.training_frame(panel, max_date=train_cutoff)

    all_dates = np.sort(train_pool["date"].unique())
    if len(all_dates) < VAL_DAYS + EMBARGO_DAYS + 20:
        raise RuntimeError("Not enough dates to train; download more history.")
    if args.cv_folds < 0:
        raise ValueError("--cv-folds must be >= 0")
    if not args.no_hparam_sweep and args.hparam_cv_folds < 1:
        raise ValueError("--hparam-cv-folds must be >= 1 when using hyperparameter sweep")

    def _cv_need_k() -> int:
        k = 0
        if not args.no_hparam_sweep:
            k = max(k, args.hparam_cv_folds)
        if args.cv_folds >= 2:
            k = max(k, args.cv_folds)
        return k

    need_cv = _cv_need_k()
    if need_cv:
        while len(all_dates) < _min_dates_for_ts_cv(need_cv):
            if not args.no_hparam_sweep and args.hparam_cv_folds > 1:
                old = args.hparam_cv_folds
                args.hparam_cv_folds -= 1
                print(
                    f">> train_pool has {len(all_dates)} trading days; "
                    f"reducing --hparam-cv-folds {old} → {args.hparam_cv_folds} for this as-of",
                    flush=True,
                )
                need_cv = _cv_need_k()
                continue
            break
        need_cv = _cv_need_k()
        if need_cv and len(all_dates) < _min_dates_for_ts_cv(need_cv):
            sweep_k = args.hparam_cv_folds if not args.no_hparam_sweep else 0
            raise RuntimeError(
                f"Need at least {_min_dates_for_ts_cv(need_cv)} trading days in train_pool for CV "
                f"(hparam-cv-folds={sweep_k} unless --no-hparam-sweep; "
                f"cv-folds={args.cv_folds}; got {len(all_dates)}). "
                "Use a later --as-of, longer history, --no-hparam-sweep, "
                "or lower --hparam-cv-folds / --cv-folds."
            )

    val_start = pd.Timestamp(all_dates[-VAL_DAYS])
    train_end = pd.Timestamp(all_dates[-(VAL_DAYS + EMBARGO_DAYS + 1)])
    train_df_full = train_pool[train_pool["date"] <= train_end]
    val_df = train_pool[train_pool["date"] >= val_start]

    max_days = args.max_train_days
    if max_days == 0:
        train_df_tune = train_df_full
    else:
        if max_days < 30:
            raise ValueError("--max-train-days must be 0 (all) or >= 30")
        train_df_tune = _restrict_to_last_trading_days(train_df_full, max_days)

    print(
        f"tune train: {len(train_df_tune):,} rows "
        f"({train_df_tune['date'].min().date()} … {train_df_tune['date'].max().date()})",
        flush=True,
    )
    print(f"full train: {len(train_df_full):,} rows up to {train_end.date()}", flush=True)
    print(f"embargo: {EMBARGO_DAYS} trading days", flush=True)
    print(f"val:     {len(val_df):,} rows from {val_start.date()}", flush=True)

    nh = len(hidden_specs)
    na = len(alphas)
    nl = len(learning_rate_inits)
    nm = len(max_iters)
    if not args.no_hparam_sweep:
        print(
            f">> Sweep {nh} hidden × {na} alpha × {nl} lr × {nm} max_iter "
            f"({args.hparam_cv_folds} val windows; pick max mean rank IC, tie-break min std)",
            flush=True,
        )
        (
            best_hidden,
            best_alpha,
            best_lr,
            best_max_iter,
            val_ic,
            val_ic_std,
            _tune_iters,
            _win_fold_ics,
            tune_best_pipe,
        ) = fit_mlp_select_hyperparams_cv_mean(
            train_pool,
            all_dates,
            args.hparam_cv_folds,
            max_days,
            train_df_tune,
            feature_columns=feature_columns,
            target_column=target_column,
            hidden_specs=hidden_specs,
            alphas=alphas,
            learning_rate_inits=learning_rate_inits,
            max_iters=max_iters,
            random_state=args.random_state,
            early_stopping=args.early_stopping,
            tol=args.tol,
            batch_size=args.batch_size,
            scaler=args.scaler,
            verbose=args.verbose,
        )
    else:
        print(
            f">> Single config (--no-hparam-sweep): last {VAL_DAYS}-day val block rank IC",
            flush=True,
        )
        best_hidden, best_alpha, best_lr, best_max_iter, val_ic, _tune_iters, tune_best_pipe = (
            fit_mlp_select_hyperparams(
                train_df_tune,
                val_df,
                feature_columns=feature_columns,
                target_column=target_column,
                hidden_specs=hidden_specs,
                alphas=alphas,
                learning_rate_inits=learning_rate_inits,
                max_iters=max_iters,
                random_state=args.random_state,
                early_stopping=args.early_stopping,
                tol=args.tol,
                batch_size=args.batch_size,
                scaler=args.scaler,
                verbose=args.verbose,
            )
        )
        val_ic_std = float("nan")

    hbest = _hidden_label(best_hidden)
    if not args.no_hparam_sweep:
        fold_ic_str = ", ".join(f"{x:.4f}" for x in _win_fold_ics)
        print(
            ">> === SELECTED HYPERPARAMETERS (highest mean CV rank IC; tie-break: lower std) ===",
            flush=True,
        )
        print(
            f"    hidden_layer_sizes=({hbest})  alpha={best_alpha:g}  "
            f"learning_rate_init={best_lr:g}  max_iter={best_max_iter}",
            flush=True,
        )
        print(
            f"    mean_CV_rank_IC={val_ic:.4f}  std_across_folds={val_ic_std:.4f}  "
            f"n_folds={len(_win_fold_ics)}",
            flush=True,
        )
        print(f"    per_fold_rank_IC=[{fold_ic_str}]", flush=True)
    else:
        print(
            f">> Best hidden=({hbest})  alpha={best_alpha:g}  lr={best_lr:g}  "
            f"max_iter={best_max_iter}  val_rank_IC={val_ic:.4f}",
            flush=True,
        )

    if args.cv_folds >= 2:
        skip_post_cv = not args.no_hparam_sweep and args.cv_folds == args.hparam_cv_folds
        if not skip_post_cv:
            print(
                f">> Time-series CV ({args.cv_folds} folds) — same hyperparameters, "
                "one refit per val window",
                flush=True,
            )
            cv_ics = run_mlp_time_series_cv(
                train_pool,
                all_dates,
                args.cv_folds,
                args.max_train_days,
                feature_columns=feature_columns,
                target_column=target_column,
                hidden_layer_sizes=best_hidden,
                alpha=best_alpha,
                learning_rate_init=best_lr,
                max_iter=best_max_iter,
                random_state=args.random_state,
                early_stopping=args.early_stopping,
                tol=args.tol,
                batch_size=args.batch_size,
                scaler=args.scaler,
                verbose=args.verbose,
            )
            print(
                f"   CV rank IC mean = {float(np.mean(cv_ics)):.4f}, "
                f"std = {float(np.std(cv_ics)):.4f}",
                flush=True,
            )
        else:
            print(
                f">> Skipping extra --cv-folds run (same {args.cv_folds} folds as hyperparameter sweep).",
                flush=True,
            )
    elif args.cv_folds == 1:
        print(">> --cv-folds 1: skipping CV (use 0 or >= 2)", flush=True)

    if not args.refit_full:
        print(">> Final model = best sweep fit (--no-refit-full)", flush=True)
        model = tune_best_pipe
    elif len(train_df_tune) < len(train_df_full):
        print(
            f">> Refitting on full train ({len(train_df_full):,} rows), "
            f"hidden=({hbest})  alpha={best_alpha:g}  lr={best_lr:g}  max_iter={best_max_iter}",
            flush=True,
        )
        model = fit_mlp_final(
            train_df_full,
            feature_columns=feature_columns,
            target_column=target_column,
            hidden_layer_sizes=best_hidden,
            alpha=best_alpha,
            learning_rate_init=best_lr,
            max_iter=best_max_iter,
            random_state=args.random_state,
            early_stopping=args.early_stopping,
            tol=args.tol,
            batch_size=args.batch_size,
            scaler=args.scaler,
            verbose=args.verbose,
        )
    else:
        print(">> Using best sweep model (tuning already used full train window)", flush=True)
        model = tune_best_pipe

    mlp_final: MLPRegressor = model.named_steps["mlp"]
    print(
        f">> Final MLP: hidden=({hbest})  alpha={best_alpha:g}  lr={best_lr:g}  "
        f"max_iter={best_max_iter}  n_iter_={mlp_final.n_iter_}",
        flush=True,
    )
    curve = getattr(mlp_final, "loss_curve_", None)
    if curve is not None and len(curve):
        print(f"   loss_curve len={len(curve)}  final_loss={float(curve[-1]):.6g}", flush=True)

    pred_df = feat.prediction_frame(panel, as_of=args.as_of)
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    main()
