"""
Self-contained “doc_suggested” feature pipeline (no dependency on feature_2 / features).

Matches the intended ``doc_suggested`` bundle from the expansion note:

- Baseline momentum / vol / liquidity / MA / RSI + cross-sectional ranks
- Rolling ``beta_60d`` and ``corr_60d`` vs benchmark index
- ``vol_60d``, ``vol_ratio_20_60``, ``drawdown_60d``

Requires ``prices`` with at least ``date``, ``stock_code``, ``close``, ``volume``;
optional ``turnover``. Requires ``index`` with ``date``, ``close`` (e.g. CSI500).

Example::

    import pandas as pd
    from feature_doc_suggested import build_features, training_frame, FEATURE_COLUMNS

    prices = pd.read_parquet("data/prices.parquet")
    idx = pd.read_parquet("data/index.parquet")
    panel = build_features(prices, idx)
    train = training_frame(panel)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMN = "target_5d"
FORWARD_HORIZON = 5

FEATURE_COLUMNS: list[str] = [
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
    "beta_60d",
    "corr_60d",
    "vol_60d",
    "vol_ratio_20_60",
    "drawdown_60d",
]


def _index_daily_returns(index: pd.DataFrame) -> pd.DataFrame:
    idx = index.sort_values("date").copy()
    idx["date"] = pd.to_datetime(idx["date"])
    ic = idx["close"].astype(float)
    out = idx[["date"]].copy()
    out["idx_ret_1d"] = ic.pct_change(1)
    return out


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"].astype(float)

    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)
    df["ret_60d"] = close.pct_change(60)

    df["vol_20d"] = df["ret_1d"].rolling(20).std()
    df["vol_60d"] = df["ret_1d"].rolling(60).std()
    v60 = df["vol_60d"].replace(0, np.nan)
    df["vol_ratio_20_60"] = df["vol_20d"] / v60

    roll_max = close.rolling(60, min_periods=40).max()
    df["drawdown_60d"] = close / roll_max - 1.0

    vol = df["volume"].astype(float)
    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std().replace(0, np.nan)
    df["volume_z_20d"] = (vol - vol_mean) / vol_std

    if "turnover" in df.columns:
        t = df["turnover"].astype(float)
        df["turnover_ma_20d"] = t.rolling(20).mean()
    else:
        df["turnover_ma_20d"] = np.nan

    df["close_over_ma20"] = close / close.rolling(20).mean() - 1.0
    df["close_over_ma60"] = close / close.rolling(60).mean() - 1.0

    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = up / down
    df["rsi_14"] = 100 - 100 / (1 + rs)

    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _roll_beta_corr_block(g: pd.DataFrame) -> pd.DataFrame:
    r = g["ret_1d"]
    b = g["idx_ret_1d"]
    cov = r.rolling(60, min_periods=40).cov(b)
    var = b.rolling(60, min_periods=40).var().replace(0, np.nan)
    out = g.copy()
    out["beta_60d"] = cov / var
    out["corr_60d"] = r.rolling(60, min_periods=40).corr(b)
    return out


def _attach_index_features(panel: pd.DataFrame, idx_feats: pd.DataFrame) -> pd.DataFrame:
    out = panel.merge(idx_feats, on="date", how="left")
    pieces: list[pd.DataFrame] = []
    for _, g in out.groupby("stock_code", sort=False):
        pieces.append(_roll_beta_corr_block(g))
    merged = pd.concat(pieces, ignore_index=True)
    return merged.drop(columns=["idx_ret_1d"], errors="ignore")


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    for base in ["ret_5d", "ret_20d", "vol_20d"]:
        panel[f"{base}_rank"] = panel.groupby("date")[base].rank(method="average", pct=True)
    return panel


def build_features(prices: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Build (date, stock_code) panel with ``FEATURE_COLUMNS`` and ``TARGET_COLUMN``."""
    required = {"date", "stock_code", "close", "volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {missing}")
    if index is None or index.empty:
        raise ValueError("build_features requires a non-empty index DataFrame")

    idx_feats = _index_daily_returns(index)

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
    return panel


def training_frame(
    panel: pd.DataFrame,
    min_date=None,
    max_date=None,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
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
    if as_of is None:
        as_of = panel["date"].max()
    as_of = pd.Timestamp(as_of)
    cols = feature_columns if feature_columns is not None else FEATURE_COLUMNS
    return panel[panel["date"] == as_of].dropna(subset=cols).copy()
