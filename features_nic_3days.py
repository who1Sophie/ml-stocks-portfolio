"""
Feature engineering for the CSI500 stock-selection baseline.
MODIFIED FOR A 3-DAY MEGA-RALLY MOMENTUM SPRINT.

The target is exactly 3 trading days. Slow 60-day features are removed.
Aggressive breakout and trend-following features are added.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# columns used downstream by the baseline
FEATURE_COLUMNS = [
    # --- Original Features (Trimmed) ---
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", 
    "vol_20d", "volume_z_20d", "turnover_ma_20d",
    "close_over_ma20", "rsi_14",
    "ret_5d_rank", "ret_20d_rank", "vol_20d_rank",
    
    # --- Short-Term Features ---
    "ret_2d", "ret_3d",
    "dist_from_ma5", "dist_from_ma10",
    "macd_10_20", 
    "vol_spike_ratio", "price_vol_sync",
    
    # --- Stolen From Friend ---
    "price_position_20d", "bb_width_20d", "macd_hist",

    # --- NEW: MEGA-RALLY MOMENTUM FEATURES ---
    "dist_from_high_20", "ma_perfect_order", 
    "vol_weighted_ret_3d", "momentum_acceleration"
]

# TARGET UPDATED TO 3 DAYS
TARGET_COLUMN = "target_3d"
FORWARD_HORIZON = 3


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that only depend on a single stock's time series."""
    df = df.sort_values("date").copy()
    close = df["close"]
    vol = df["volume"].astype(float)

    # ---------------------------------------------------------
    # ORIGINAL STARTER FEATURES (60-day removed)
    # ---------------------------------------------------------
    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)

    df["vol_20d"] = df["ret_1d"].rolling(20).std()

    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std().replace(0, np.nan)
    df["volume_z_20d"] = (vol - vol_mean) / vol_std

    if "turnover" in df.columns:
        df["turnover_ma_20d"] = df["turnover"].astype(float).rolling(20).mean()
    else:
        df["turnover_ma_20d"] = np.nan

    df["close_over_ma20"] = close / close.rolling(20).mean() - 1.0

    # Original RSI-14
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rs = up / down
    df["rsi_14"] = 100 - 100 / (1 + rs)

    # ---------------------------------------------------------
    # SHORT-TERM FEATURES
    # ---------------------------------------------------------
    df["ret_2d"] = close.pct_change(2)
    df["ret_3d"] = close.pct_change(3)
    
    df["dist_from_ma5"] = (close / close.rolling(5).mean()) - 1.0
    df["dist_from_ma10"] = (close / close.rolling(10).mean()) - 1.0
    
    ema_10 = close.ewm(span=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    df["macd_10_20"] = ema_10 - ema_20
    
    vol_ma_5 = vol.rolling(5).mean()
    df["vol_spike_ratio"] = vol / (vol_ma_5 + 1e-9)
    
    price_up = (df["ret_1d"] > 0).astype(int)
    vol_up = (vol.pct_change(1) > 0).astype(int)
    df["price_vol_sync"] = price_up * vol_up
    
    # ---------------------------------------------------------
    # STOLEN FROM FRIEND
    # ---------------------------------------------------------
    high_20 = close.rolling(20).max()
    low_20 = close.rolling(20).min()
    df["price_position_20d"] = (close - low_20) / (high_20 - low_20 + 1e-9) 
    
    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    bb_upper = sma_20 + (2 * std_20)
    bb_lower = sma_20 - (2 * std_20)
    df["bb_width_20d"] = (bb_upper - bb_lower) / (sma_20 + 1e-9)
    
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd_line - macd_signal

    # ---------------------------------------------------------
    # NEW: MEGA-RALLY MOMENTUM FEATURES
    # ---------------------------------------------------------
    # 1. Distance from High (Breakout Proximity)
    df["dist_from_high_20"] = close / high_20
    
    # 2. Moving Average Alignment (Perfect Uptrend)
    ma_5 = close.rolling(5).mean()
    ma_10 = close.rolling(10).mean()
    ma_20 = sma_20
    df["ma_perfect_order"] = ((ma_5 > ma_10) & (ma_10 > ma_20)).astype(int)
    
    # 3. Volume-Weighted Momentum (Money Flow)
    df["vol_weighted_ret_3d"] = df["ret_3d"] * df["volume_z_20d"]
    
    # 4. Acceleration (Momentum of Momentum)
    df["momentum_acceleration"] = df["ret_1d"] - (df["ret_3d"] / 3.0)

    # ---------------------------------------------------------
    # TARGET DEFINITION (3-DAY HORIZON)
    # ---------------------------------------------------------
    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-sectional rank of selected features (values in [0, 1])."""
    for base in ["ret_5d", "ret_20d", "vol_20d"]:
        panel[f"{base}_rank"] = (
            panel.groupby("date")[base].rank(method="average", pct=True)
        )
    return panel


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Build a (date, stock_code) panel of features + target."""
    required = {"date", "stock_code", "close", "volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {missing}")

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    gb = prices.groupby("stock_code", group_keys=True)
    try:
        panel = gb.apply(_per_stock_features, include_groups=False)
    except TypeError:  # pandas<2.2
        panel = gb.apply(_per_stock_features)
        if "stock_code" in panel.columns:
            panel = panel.reset_index(drop=True)
        else:
            panel = panel.reset_index(level=0).reset_index(drop=True)
    else:
        panel = panel.reset_index(level=0).reset_index(drop=True)
    panel = _cross_sectional_ranks(panel)
    return panel


def training_frame(panel: pd.DataFrame, min_date=None, max_date=None) -> pd.DataFrame:
    """Rows usable for supervised training: all features present AND target present."""
    df = panel.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    if min_date is not None:
        df = df[df["date"] >= pd.Timestamp(min_date)]
    if max_date is not None:
        df = df[df["date"] <= pd.Timestamp(max_date)]
    return df


def prediction_frame(panel: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Rows for a single prediction date (defaults to the latest date)."""
    if as_of is None:
        as_of = panel["date"].max()
    as_of = pd.Timestamp(as_of)
    df = panel[panel["date"] == as_of].dropna(subset=FEATURE_COLUMNS).copy()
    return df
