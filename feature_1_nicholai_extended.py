"""
Extended Nicholai feature panel (**copy** of ``feature_1_nicholai.py`` plus extras).

Keeps ``feature_1_nicholai.py`` unchanged for reproducibility; use this module with
``--features-module feature_1_nicholai_extended``.

See module docstring in that file's history — additions include wired friend feats,
intraday OHLC feats, Amihud, index excess returns, risk_adj_5d, extra ranks.
Requires ``open/high/low``, ``data/index.parquet`` (or pass ``index_df``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_DATA_DIR = Path(__file__).resolve().parent / "data"
_DEFAULT_INDEX = _DATA_DIR / "index.parquet"

FEATURE_COLUMNS = [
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
    "ret_2d",
    "ret_3d",
    "dist_from_ma5",
    "dist_from_ma10",
    "macd_10_20",
    "vol_spike_ratio",
    "price_vol_sync",
    "price_position_20d",
    "bb_width_20d",
    "macd_hist",
    "clv_1d",
    "hl_range_pct",
    "overnight_gap_1d",
    "parkinson_var_10d",
    "amihud_1d",
    "amihud_ma10",
    "ret_1d_ex_idx",
    "ret_5d_ex_idx",
    "risk_adj_5d",
    "ret_1d_rank",
    "ret_10d_rank",
    "rsi_14_rank",
    "close_over_ma20_rank",
    "volume_z_20d_rank",
    "price_position_20d_rank",
]

TARGET_COLUMN = "target_5d"
FORWARD_HORIZON = 5

_VOL_FLOOR = 1e-8
_EPS = 1e-12


def _load_default_index() -> pd.DataFrame:
    if not _DEFAULT_INDEX.is_file():
        raise FileNotFoundError(
            f"feature_1_nicholai_extended needs {_DEFAULT_INDEX} for index-relative features. "
            "Run: python download_data.py --update --end <YYYYMMDD>"
        )
    return pd.read_parquet(_DEFAULT_INDEX)


def _per_stock_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)

    for col in ("open", "high", "low"):
        if col not in df.columns:
            raise ValueError(
                "feature_1_nicholai_extended expects prices with open/high/low columns."
            )
    opn = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    df["ret_1d"] = close.pct_change(1)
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

    df["ret_2d"] = close.pct_change(2)
    df["ret_3d"] = close.pct_change(3)
    df["dist_from_ma5"] = close / close.rolling(5).mean() - 1.0
    df["dist_from_ma10"] = close / close.rolling(10).mean() - 1.0

    ema_10 = close.ewm(span=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    df["macd_10_20"] = ema_10 - ema_20

    vol_ma_5 = vol.rolling(5).mean()
    df["vol_spike_ratio"] = vol / (vol_ma_5 + _EPS)

    price_up = (df["ret_1d"] > 0).astype(int)
    vol_up = (vol.pct_change(1) > 0).astype(int)
    df["price_vol_sync"] = price_up * vol_up

    high_20 = close.rolling(20).max()
    low_20 = close.rolling(20).min()
    df["price_position_20d"] = (close - low_20) / (high_20 - low_20 + _EPS)

    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    bb_upper = sma_20 + (2 * std_20)
    bb_lower = sma_20 - (2 * std_20)
    df["bb_width_20d"] = (bb_upper - bb_lower) / (sma_20 + _EPS)

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = macd_line - macd_signal

    denom_hl = (high - low).abs() + _EPS
    df["clv_1d"] = (close - low) / denom_hl
    df["hl_range_pct"] = (high - low) / (close + _EPS)

    prev_close = close.shift(1)
    df["overnight_gap_1d"] = (opn - prev_close) / (prev_close + _EPS)

    log_hl = np.log(high / (low + _EPS))
    df["parkinson_var_10d"] = (
        np.square(log_hl).rolling(10, min_periods=5).mean() / (4.0 * np.log(2.0))
    )

    if "amount" in df.columns:
        amt = df["amount"].astype(float).replace(0, np.nan)
        df["amihud_1d"] = df["ret_1d"].abs() / (amt + _EPS)
    else:
        dollar_vol = close * vol
        df["amihud_1d"] = df["ret_1d"].abs() / (dollar_vol + _EPS)
    df["amihud_ma10"] = df["amihud_1d"].rolling(10, min_periods=5).mean()

    df["risk_adj_5d"] = df["ret_5d"] / (df["vol_20d"].abs() + _VOL_FLOOR)

    df[TARGET_COLUMN] = close.shift(-FORWARD_HORIZON) / close - 1.0
    return df


def _attach_index_returns(panel: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    ix = index_df.sort_values("date").copy()
    ix["date"] = pd.to_datetime(ix["date"])
    ic = ix["close"].astype(float)
    ix["idx_ret_1d"] = ic.pct_change(1)
    ix["idx_ret_5d"] = ic.pct_change(5)
    m = ix[["date", "idx_ret_1d", "idx_ret_5d"]]
    out = panel.merge(m, on="date", how="left")
    out["ret_1d_ex_idx"] = out["ret_1d"] - out["idx_ret_1d"]
    out["ret_5d_ex_idx"] = out["ret_5d"] - out["idx_ret_5d"]
    return out.drop(columns=["idx_ret_1d", "idx_ret_5d"], errors="ignore")


def _cross_sectional_ranks(panel: pd.DataFrame) -> pd.DataFrame:
    specs = (
        ("ret_5d", "ret_5d_rank"),
        ("ret_20d", "ret_20d_rank"),
        ("vol_20d", "vol_20d_rank"),
        ("ret_1d", "ret_1d_rank"),
        ("ret_10d", "ret_10d_rank"),
        ("rsi_14", "rsi_14_rank"),
        ("close_over_ma20", "close_over_ma20_rank"),
        ("volume_z_20d", "volume_z_20d_rank"),
        ("price_position_20d", "price_position_20d_rank"),
    )
    for base, col in specs:
        panel[col] = panel.groupby("date")[base].rank(method="average", pct=True)
    return panel


def build_features(
    prices: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required = {"date", "stock_code", "close", "volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices is missing required columns: {missing}")

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])

    idx = index_df if index_df is not None else _load_default_index()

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

    panel = _attach_index_returns(panel, idx)
    panel = _cross_sectional_ranks(panel)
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
