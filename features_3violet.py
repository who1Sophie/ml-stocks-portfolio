"""
Modified Feature engineering for the CSI500 stock-selection.
Added indicators for Daily Limits, Capital Flow (Amount Z-score), 
and Relative Strength Ranks to capture high-momentum breakouts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Updated columns to include Sentiment and Capital Flow indicators
FEATURE_COLUMNS = [
    # --- Original & Momentum Features ---
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", 
    "rsi_14", "macd_10_20", "ret_1d_rank",
    
    # --- Capital Flow & Liquidity (The "Big Money" indicators) ---
    "amount_z_20d",      # Transaction value intensity
    "turnover_ma_20d", 
    "vol_spike_ratio",   # Detects abnormal volume surges
    "vol_spike_rank",    # Ranks stocks by volume intensity
    
    # --- Sentiment & Technical Breaks ---
    "is_near_limit",     # Detects if a stock hit the 10% or 20% ceiling
    "dist_from_ma20",    # Trend strength
    "close_over_ma60",
    
    # --- Cross-Sectional Relative Strength ---
    "ret_5d_rank", "ret_20d_rank", "rsi_rank"
]

TARGET_COLUMN = "target_5d"
FORWARD_HORIZON = 5


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that only depend on a single stock's time series."""
    df = df.sort_values("date").copy()
    close = df["close"]
    vol = df["volume"].astype(float)
    amount = df["amount"].astype(float) if "amount" in df.columns else (close * vol)

    # 1. Price Momentum
    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)

    # 2. Capital Flow Proxy (Amount-based Z-Score)
    # This captures the "Capital Flow" (资金流向) seen in Eastmoney
    amt_mean = amount.rolling(20).mean()
    amt_std = amount.rolling(20).std().replace(0, np.nan)
    df["amount_z_20d"] = (amount - amt_mean) / amt_std

    # 3. Volume Surge (The "Momentum Overlay")
    vol_ma_20 = vol.rolling(20).mean()
    df["vol_spike_ratio"] = vol / (vol_ma_20 + 1e-9)

    # 4. Limit-Up Detection (Sentiment Filter)
    # In China, 10% (Main) or 20% (STAR/GEM) are the limits.
    # We flag returns > 9.7% to catch stocks hitting the daily ceiling.
    df["is_near_limit"] = (df["ret_1d"] >= 0.097).astype(float)

    # 5. Technical Trends
    df["dist_from_ma20"] = (close / close.rolling(20).mean()) - 1.0
    df["close_over_ma60"] = (close / close.rolling(60).mean()) - 1.0
    
    ema_10 = close.ewm(span=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    df["macd_10_20"] = ema_10 - ema_20

    # 6. RSI (Relative Strength)
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    df["rsi_14"] = 100 - 100 / (1 + (up / down))

    if "turnover" in df.columns:
        df["turnover_ma_20d"] = df["turnover"].astype(float).rolling(20).mean()
    else:
        df["turnover_ma_20d"] = np.nan

    # Target: 5-day forward return
    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily cross-sectional rank of features to find market leaders."""
    # Ranking by these factors identifies the "Top 50" leaders on any day
    rank_targets = {
        "ret_1d": "ret_1d_rank",
        "ret_5d": "ret_5d_rank", 
        "ret_20d": "ret_20d_rank",
        "rsi_14": "rsi_rank",
        "vol_spike_ratio": "vol_spike_rank"
    }
    
    for feature, rank_name in rank_targets.items():
        panel[rank_name] = (
            panel.groupby("date")[feature].rank(method="average", pct=True)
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
    
    # Process each stock
    gb = prices.groupby("stock_code", group_keys=True)
    try:
        panel = gb.apply(_per_stock_features, include_groups=False)
    except TypeError: # Compatibility for older pandas
        panel = gb.apply(_per_stock_features)
        panel = panel.reset_index(level=0 if "stock_code" not in panel.columns else None, drop=True if "stock_code" in panel.columns else False)
    else:
        panel = panel.reset_index(level=0).reset_index(drop=True)
    
    # Apply cross-sectional ranking
    panel = _cross_sectional_ranks(panel)
    return panel

# training_frame and prediction_frame remain the same as the original script