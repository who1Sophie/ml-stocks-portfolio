"""
Linear-model-friendly features derived from ``features_orig``.

Compared to ``features_orig.py``:
- Same **5-day forward target** (``target_5d``, ``FORWARD_HORIZON = 5``) so baselines stay compatible.
- **Short-horizon returns** (``ret_2d``, ``ret_3d``) closer to the prediction horizon than ``ret_60d``.
- **Risk-adjusted short momentum** ``risk_adj_5d`` = ``ret_5d / (vol_20d + eps)`` — linear models often pick this
  up cleanly when raw return scales with volatility.
- **Extra cross-sectional ranks** for levels that were previously raw-only (``ret_1d``, ``ret_10d``, ``rsi_14``,
  distance-to-MA) — ranks in ``[0, 1]`` reduce outlier leverage vs one global scaler.
- **Daily cross-sectional z-scores** for ``ret_5d`` and ``vol_20d`` (``*_cs_z``) so each day is
  comparable in-distribution across names (helps Ridge / ElasticNet after per-feature scaling).

No method guarantees "high return"; use walk-forward validation and hold out live windows for real checks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    # --- Time-series (same spirit as features_orig + short horizons) ---
    "ret_1d",
    "ret_2d",
    "ret_3d",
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
    "risk_adj_5d",
    # --- Cross-sectional ranks (original + extras for linear stability) ---
    "ret_1d_rank",
    "ret_5d_rank",
    "ret_10d_rank",
    "ret_20d_rank",
    "rsi_14_rank",
    "close_over_ma20_rank",
    "close_over_ma60_rank",
    "vol_20d_rank",
    # --- Per-date cross-sectional z-scores (names comparable within each session) ---
    "ret_5d_cs_z",
    "vol_20d_cs_z",
]

TARGET_COLUMN = "target_5d"
FORWARD_HORIZON = 5
_VOL_FLOOR = 1e-8


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"]
    vol = df["volume"].astype(float)

    df["ret_1d"] = close.pct_change(1)
    df["ret_2d"] = close.pct_change(2)
    df["ret_3d"] = close.pct_change(3)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)
    df["ret_60d"] = close.pct_change(60)

    df["vol_20d"] = df["ret_1d"].rolling(20).std()

    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std().replace(0, np.nan)
    df["volume_z_20d"] = (vol - vol_mean) / vol_std

    if "turnover" in df.columns:
        df["turnover_ma_20d"] = df["turnover"].astype(float).rolling(20).mean()
    else:
        df["turnover_ma_20d"] = np.nan

    df["close_over_ma20"] = close / close.rolling(20).mean() - 1.0
    df["close_over_ma60"] = close / close.rolling(60).mean() - 1.0

    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = up / down
    df["rsi_14"] = 100 - 100 / (1 + rs)

    df["risk_adj_5d"] = df["ret_5d"] / (df["vol_20d"].abs() + _VOL_FLOOR)

    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    rank_candidates = [
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "rsi_14",
        "close_over_ma20",
        "close_over_ma60",
        "vol_20d",
    ]
    for base in rank_candidates:
        col = f"{base}_rank"
        panel[col] = panel.groupby("date")[base].rank(method="average", pct=True)
    return panel


def _cross_sectional_z(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:

        def _z(s: pd.Series) -> pd.Series:
            mu = s.mean()
            sig = s.std()
            if sig == 0 or pd.isna(sig):
                return s * 0.0
            return (s - mu) / (sig + 1e-12)

        panel[f"{c}_cs_z"] = panel.groupby("date")[c].transform(_z)
    return panel


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    required = {"date", "stock_code", "close", "volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {missing}")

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

    panel = _cross_sectional_ranks(panel)
    panel = _cross_sectional_z(panel, ["ret_5d", "vol_20d"])
    return panel


def training_frame(panel: pd.DataFrame, min_date=None, max_date=None) -> pd.DataFrame:
    df = panel.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    if min_date is not None:
        df = df[df["date"] >= pd.Timestamp(min_date)]
    if max_date is not None:
        df = df[df["date"] <= pd.Timestamp(max_date)]
    return df


def prediction_frame(panel: pd.DataFrame, as_of=None) -> pd.DataFrame:
    if as_of is None:
        as_of = panel["date"].max()
    as_of = pd.Timestamp(as_of)
    df = panel[panel["date"] == as_of].dropna(subset=FEATURE_COLUMNS).copy()
    return df
