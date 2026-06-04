# Feature engineering guide

Single place to extend inputs for the baseline / XGBoost pipeline: **`features.py`**. The training and prediction scripts read whatever columns you list in **`FEATURE_COLUMNS`** (plus **`TARGET_COLUMN`** for supervised rows).

## Current feature set

**Per-stock time series** (`_per_stock_features`, grouped by `stock_code`):

| Column | Description |
|--------|-------------|
| `ret_1d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d` | Close-to-close returns over those lags |
| `vol_20d` | 20-trading-day rolling std of `ret_1d` |
| `volume_z_20d` | Volume z-score vs 20d mean / std |
| `turnover_ma_20d` | 20d mean turnover (NaN if `turnover` missing in `prices`) |
| `close_over_ma20`, `close_over_ma60` | Close / moving average − 1 |
| `rsi_14` | 14-period RSI |

**Cross-sectional ranks** (`_cross_sectional_ranks`, by `date`): pct rank in \([0,1]\) for `ret_5d`, `ret_20d`, `vol_20d` → `ret_5d_rank`, `ret_20d_rank`, `vol_20d_rank`.

**Target:** `target_5d` = 5-trading-day forward return on the forward-adjusted close (`FORWARD_HORIZON = 5` in `features.py`).

**Minimum `prices` columns:** `date`, `stock_code`, `close`, `volume`. Optional: `turnover`, and OHLC / `amount` if you engineer from them.

## How to add features

1. **Per-name signals** (lags, volatility, volume patterns, etc.): add columns inside **`_per_stock_features`**, following the existing pattern (sort by `date`, compute from `close` / `volume` / other raw fields).

2. **Cross-sectional transforms** (daily rank, daily z-score, later: industry neutralization): extend **`_cross_sectional_ranks`** or add a helper and call it from **`build_features`** after the per-stock pass.

3. **Register for the model:** append new names to **`FEATURE_COLUMNS`**.  
   **`training_frame`** keeps rows where all `FEATURE_COLUMNS` and **`TARGET_COLUMN`** are non-null. **`prediction_frame`** requires all `FEATURE_COLUMNS` non-null on the as-of date. If you omit a name from `FEATURE_COLUMNS`, the model will not use it.

4. **Warm-up and NaNs:** long lookbacks (e.g. 60d) leave early history as NaN per stock; those rows drop out of training until all features are valid. Shorter windows or an explicit `fillna` policy changes how much data you keep—choose deliberately.

5. **Leakage check:** features at date \(t\) must only use information available at \(t\). The target already uses `close.shift(-FORWARD_HORIZON)`; do not inject future prices or same-day targets into features.

## Quick verification

After changes: load `data/prices.parquet`, run **`build_features`**, then spot-check one ticker over time and one calendar date across names to confirm definitions and missingness.

## Related code

- **`build_features(prices)`** — full panel.
- **`training_frame(panel, min_date=..., max_date=...)`** — rows used for fitting.
- **`prediction_frame(panel, as_of=...)`** — single-day scoring slice for submission.

Tuning and baseline scripts import these; no need to change them unless you change column contracts or the target definition.
