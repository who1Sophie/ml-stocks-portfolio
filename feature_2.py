"""
Extended feature set (see docs/2026-05-01_143000_feature-expansion-ideas.md).

Adds OHLC / intraday range, longer-horizon risk shape, liquidity proxies, and
benchmark-relative signals from ``data/index.parquet``.

**Presets** (ablation groups; see ``FEATURE_PRESETS``) select ``FEATURE_COLUMNS``
without editing lists. Typical use with competition baselines::

    FEATURE_PRESET=doc_suggested python baseline_mlp.py --as-of 20260421
    python baseline_mlp.py --feature-preset plus_index --as-of 20260421

``--feature-preset`` must appear on the argv **before** ``from features import``
runs in the baseline process; the bundled baselines call
``apply_feature_preset_from_argv()`` at import time to set ``FEATURE_PRESET``.

Direct use::

    from feature_2 import build_features, feature_columns_for_preset
    cols = feature_columns_for_preset("plus_index")
    panel = build_features(prices, index_df)
    train = training_frame(panel, feature_columns=cols)

The target matches the original baseline: 5-day forward return on forward-adjusted close.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

TARGET_COLUMN = "target_5d"
FORWARD_HORIZON = 5

_COL_BASELINE: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "vol_20d",
    "volume_z_20d",
    "turnover_ma_20d",
    "close_over_ma20",
    "close_over_ma60",
    "rsi_14",
    "ret_5d_rank",
    "ret_20d_rank",
    "vol_20d_rank",
)

_COL_OHLC: tuple[str, ...] = (
    "ret_overnight_1d",
    "ret_intraday_1d",
    "hl_range_1d",
    "close_in_range_1d",
    "tr_pct_1d",
    "body_pct_range",
)

_COL_VOL: tuple[str, ...] = (
    "vol_60d",
    "vol_ratio_20_60",
    "vol_down_20d",
    "vol_up_20d",
    "ret_skew_60d",
    "drawdown_60d",
)

_COL_LIQ: tuple[str, ...] = (
    "turnover_z_20d",
    "volume_ma5_over_ma20",
    "amihud_20d",
)

_COL_IDX_EXCESS: tuple[str, ...] = (
    "ret_5d_excess",
    "ret_20d_excess",
    "ret_60d_excess",
)

_COL_IDX_BC: tuple[str, ...] = ("beta_60d", "corr_60d")

_COL_EXTRA_RANKS: tuple[str, ...] = (
    "hl_range_1d_rank",
    "ret_5d_excess_rank",
    "amihud_20d_rank",
)

_DOC_SUGGESTED_CORE: tuple[str, ...] = (
    _COL_BASELINE + _COL_IDX_BC + ("vol_60d", "vol_ratio_20_60", "drawdown_60d")
)

FEATURE_PRESETS: dict[str, tuple[str, ...]] = {
    "full": (
        _COL_BASELINE
        + _COL_OHLC
        + _COL_VOL
        + _COL_LIQ
        + _COL_IDX_EXCESS
        + _COL_IDX_BC
        + _COL_EXTRA_RANKS
    ),
    "baseline": _COL_BASELINE,
    "plus_index": _COL_BASELINE + _COL_IDX_BC,
    "plus_ohlc": _COL_BASELINE + _COL_OHLC,
    "plus_vol": _COL_BASELINE + _COL_VOL,
    "plus_liq": _COL_BASELINE + _COL_LIQ + ("amihud_20d_rank",),
    "plus_excess": _COL_BASELINE + _COL_IDX_EXCESS,
    "doc_suggested": _DOC_SUGGESTED_CORE,
    "doc_suggested_ohlc": _DOC_SUGGESTED_CORE + _COL_OHLC,
}

DEFAULT_FEATURE_PRESET = "full"


def list_feature_presets() -> list[str]:
    return sorted(FEATURE_PRESETS.keys())


def feature_columns_for_preset(name: str) -> list[str]:
    key = name.strip().lower()
    if key not in FEATURE_PRESETS:
        raise ValueError(
            f"Unknown feature preset {name!r}. "
            f"Choose one of: {', '.join(list_feature_presets())}"
        )
    return list(FEATURE_PRESETS[key])


def apply_feature_preset_from_argv() -> None:
    """If argv contains ``--feature-preset X`` or ``--feature-preset=X``, set ``FEATURE_PRESET``."""
    for i, a in enumerate(sys.argv):
        if a == "--feature-preset" and i + 1 < len(sys.argv):
            os.environ["FEATURE_PRESET"] = sys.argv[i + 1].strip().lower()
            return
        if a.startswith("--feature-preset="):
            os.environ["FEATURE_PRESET"] = a.split("=", 1)[1].strip().lower()
            return


FEATURE_COLUMNS: list[str] = list(FEATURE_PRESETS["full"])


def _index_feature_table(index: pd.DataFrame) -> pd.DataFrame:
    """Daily benchmark returns from index OHLCV (same calendar as stocks)."""
    idx = index.sort_values("date").copy()
    idx["date"] = pd.to_datetime(idx["date"])
    ic = idx["close"].astype(float)
    out = idx[["date"]].copy()
    out["idx_ret_1d"] = ic.pct_change(1)
    out["idx_ret_5d"] = ic.pct_change(5)
    out["idx_ret_20d"] = ic.pct_change(20)
    out["idx_ret_60d"] = ic.pct_change(60)
    return out


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline per-stock features + OHLC / risk / liquidity (no index merge yet)."""
    df = df.sort_values("date").copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    open_ = df["open"].astype(float)

    prev_close = close.shift(1)

    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)
    df["ret_60d"] = close.pct_change(60)

    df["vol_20d"] = df["ret_1d"].rolling(20).std()
    df["vol_60d"] = df["ret_1d"].rolling(60).std()
    v60 = df["vol_60d"].replace(0, np.nan)
    df["vol_ratio_20_60"] = df["vol_20d"] / v60

    # Clip-based partial volatility: rolling std of negative / positive legs only
    # (masking with NaN yields almost no full windows of 20 negatives → was all-NaN).
    df["vol_down_20d"] = df["ret_1d"].clip(upper=0).rolling(20).std()
    df["vol_up_20d"] = df["ret_1d"].clip(lower=0).rolling(20).std()

    df["ret_skew_60d"] = df["ret_1d"].rolling(60, min_periods=40).skew()
    roll_max = close.rolling(60, min_periods=40).max()
    df["drawdown_60d"] = close / roll_max - 1.0

    vol = df["volume"].astype(float)
    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std().replace(0, np.nan)
    df["volume_z_20d"] = (vol - vol_mean) / vol_std
    short_ma = vol.rolling(5).mean()
    long_ma = vol.rolling(20).mean().replace(0, np.nan)
    df["volume_ma5_over_ma20"] = short_ma / long_ma

    if "turnover" in df.columns:
        t = df["turnover"].astype(float)
        df["turnover_ma_20d"] = t.rolling(20).mean()
        t_mu = t.rolling(20).mean()
        t_sd = t.rolling(20).std().replace(0, np.nan)
        df["turnover_z_20d"] = (t - t_mu) / t_sd
    else:
        df["turnover_ma_20d"] = np.nan
        df["turnover_z_20d"] = np.nan

    if "amount" in df.columns:
        amt = df["amount"].astype(float).replace(0, np.nan)
        df["amihud_20d"] = (df["ret_1d"].abs() / amt).rolling(20).mean()
    else:
        df["amihud_20d"] = np.nan

    df["close_over_ma20"] = close / close.rolling(20).mean() - 1.0
    df["close_over_ma60"] = close / close.rolling(60).mean() - 1.0

    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = up / down
    df["rsi_14"] = 100 - 100 / (1 + rs)

    # overnight vs intraday (forward-adjusted prices: consistent gap interpretation)
    df["ret_overnight_1d"] = open_ / prev_close - 1.0
    df["ret_intraday_1d"] = close / open_ - 1.0
    df["hl_range_1d"] = (high - low) / close.replace(0, np.nan)
    hl = high - low
    df["close_in_range_1d"] = np.where(
        hl > 0, (close - low) / hl, np.nan
    )
    tr = np.maximum.reduce(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ]
    )
    df["tr_pct_1d"] = tr / close.replace(0, np.nan)
    df["body_pct_range"] = np.where(
        hl > 0, (close - open_).abs() / hl, np.nan
    )

    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _attach_index_features(panel: pd.DataFrame, idx_feats: pd.DataFrame) -> pd.DataFrame:
    """Merge benchmark returns and rolling beta / corr vs index."""
    out = panel.merge(idx_feats, on="date", how="left")

    out["ret_5d_excess"] = out["ret_5d"] - out["idx_ret_5d"]
    out["ret_20d_excess"] = out["ret_20d"] - out["idx_ret_20d"]
    out["ret_60d_excess"] = out["ret_60d"] - out["idx_ret_60d"]

    def _roll_beta_corr(g: pd.DataFrame) -> pd.DataFrame:
        r = g["ret_1d"]
        b = g["idx_ret_1d"]
        cov = r.rolling(60, min_periods=40).cov(b)
        var = b.rolling(60, min_periods=40).var().replace(0, np.nan)
        g = g.copy()
        g["beta_60d"] = cov / var
        g["corr_60d"] = r.rolling(60, min_periods=40).corr(b)
        return g

    pieces: list[pd.DataFrame] = []
    for _, g in out.groupby("stock_code", sort=False):
        pieces.append(_roll_beta_corr(g))
    return pd.concat(pieces, ignore_index=True)


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    for base in ["ret_5d", "ret_20d", "vol_20d"]:
        panel[f"{base}_rank"] = panel.groupby("date")[base].rank(
            method="average", pct=True
        )
    for base in ["hl_range_1d", "ret_5d_excess", "amihud_20d"]:
        col = f"{base}_rank"
        panel[col] = panel.groupby("date")[base].rank(method="average", pct=True)
    return panel


def build_features(prices: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Build panel: baseline + extensions; requires OHLC on ``prices`` and index bars.

    Parameters
    ----------
    prices : DataFrame
        ``date``, ``stock_code``, ``open``, ``high``, ``low``, ``close``, ``volume``;
        optional ``amount``, ``turnover``.
    index : DataFrame
        Daily benchmark (e.g. ``data/index.parquet``): at least ``date``, ``close``.

    Returns
    -------
    DataFrame
        ``FEATURE_COLUMNS`` + ``TARGET_COLUMN`` (+ helper cols ``idx_ret_*`` used
        for excess returns; safe to ignore downstream).
    """
    required = {"date", "stock_code", "close", "volume", "open", "high", "low"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {missing}")
    if index is None or index.empty:
        raise ValueError("feature_2.build_features requires a non-empty index DataFrame")

    idx_feats = _index_feature_table(index)

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    gb = prices.groupby("stock_code", group_keys=True)
    try:
        panel = gb.apply(_per_stock_features, include_groups=False)
    except TypeError:
        panel = gb.apply(_per_stock_features)
        if "stock_code" in panel.columns:
            panel = panel.reset_index(drop=True)
        else:
            panel = panel.reset_index(level=0).reset_index(drop=True)
    else:
        panel = panel.reset_index(level=0).reset_index(drop=True)

    panel = _attach_index_features(panel, idx_feats)
    panel = _cross_sectional_ranks(panel)

    # drop index helper columns from leaking into accidental feature lists
    drop_helpers = ["idx_ret_1d", "idx_ret_5d", "idx_ret_20d", "idx_ret_60d"]
    panel = panel.drop(columns=[c for c in drop_helpers if c in panel.columns])
    return panel


def training_frame(
    panel: pd.DataFrame,
    min_date=None,
    max_date=None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Supervised rows with all features (or a subset) and target present."""
    cols = feature_columns if feature_columns is not None else FEATURE_COLUMNS
    df = panel.dropna(subset=cols + [TARGET_COLUMN]).copy()
    if min_date is not None:
        df = df[df["date"] >= pd.Timestamp(min_date)]
    if max_date is not None:
        df = df[df["date"] <= pd.Timestamp(max_date)]
    return df


def prediction_frame(
    panel: pd.DataFrame,
    as_of=None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Single-date slice for inference."""
    if as_of is None:
        as_of = panel["date"].max()
    as_of = pd.Timestamp(as_of)
    cols = feature_columns if feature_columns is not None else FEATURE_COLUMNS
    df = panel[panel["date"] == as_of].dropna(subset=cols).copy()
    return df
