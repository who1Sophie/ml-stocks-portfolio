# Comparison: `features_1`, `features_1_nicholai`, `feature_1_nicholai_extended`, `features_orig`

**Written:** 2026-05-10 01:58:00  

**Note on names:** This compares the repo modules `features_1.py`, `features_1_nicholai.py`, `feature_1_nicholai_extended.py`, and `features_orig.py`. If you meant “features nicholai” without the `_1_`, the parallel file here is **`features_1_nicholai.py`** (there is no `features_nicholai.py` in this repo).

---

## One-line summary

| Module | Role |
|--------|------|
| `features_orig.py` | Minimal course-style baseline: momentum/vol/RSI + 3 cross-sectional ranks. |
| `features_1.py` | **Extension of orig**: adds short-horizon returns, MA distance, MACD(10,20), volume spike, price–volume sync; same 3 ranks as orig. |
| `features_1_nicholai.py` | **Alias / stub**: `from features_1 import *` — behavior matches **`features_1`** exactly today. |
| `feature_1_nicholai_extended.py` | **Largest panel**: reproduces the `features_1`-style core in one file, then adds OHLC-level, liquidity, volatility, index-relative, and extra rank features; **requires** `open`/`high`/`low` and **`data/index.parquet`** (or pass `index_df`). |

---

## Counts and contracts

| | `features_orig` | `features_1` / `features_1_nicholai` | `feature_1_nicholai_extended` |
|---|------------------|--------------------------------------|-------------------------------|
| **`FEATURE_COLUMNS` size** | 15 | 25 | 42 |
| **`TARGET_COLUMN` / horizon** | `target_5d`, 5 days | same | same |
| **Price inputs required** | `date`, `stock_code`, `close`, `volume` | same | same **plus** `open`, `high`, `low` |
| **Optional** | `turnover`; docstring also mentions `amount` | `turnover` | `turnover`; `amount` used for Amihud if present |
| **External data** | none | none | **`index.parquet`** merged by date for index excess returns (or `index_df` argument) |
| **`build_features` signature** | `build_features(prices)` | `build_features(prices)` | `build_features(prices, index_df=None)` |

---

## Feature sets (conceptual)

### `features_orig.py`

- **Returns:** 1d, 5d, 10d, 20d, 60d.
- **Risk / volume:** `vol_20d` (std of daily returns), `volume_z_20d`, `turnover_ma_20d` (if `turnover` exists).
- **Level vs trend:** `close_over_ma20`, `close_over_ma60`, `rsi_14`.
- **Cross-sectional ranks (pct rank by date):** `ret_5d`, `ret_20d`, `vol_20d`.

### `features_1.py` (and thus `features_1_nicholai.py`)

Everything in **`features_orig`**, plus:

- **Shorter trends:** `ret_2d`, `ret_3d`, `dist_from_ma5`, `dist_from_ma10`.
- **Momentum:** `macd_10_20` (EMA10 − EMA20).
- **Volume / interaction:** `vol_spike_ratio` (volume vs 5d MA), `price_vol_sync` (both ret and volume up).

Ranks unchanged vs orig (still only ranks on `ret_5d`, `ret_20d`, `vol_20d`).

### `feature_1_nicholai_extended.py`

Everything the extended module implements in the **same spirit** as `features_1` (overlapping definitions for shared columns), **plus**:

- **Position / bands:** `price_position_20d` (close within 20d high–low), `bb_width_20d` (Bollinger band width / SMA), `macd_hist` (MACD line minus signal, 12–26 with 9 signal).
- **Intraday / OHLC:** `clv_1d` (close location value), `hl_range_pct`, `overnight_gap_1d` (open vs prior close), `parkinson_var_10d` (high–low volatility proxy).
- **Liquidity:** `amihud_1d`, `amihud_ma10` (uses `amount` if available, else proxy from `close * volume`).
- **Benchmark-relative:** `ret_1d_ex_idx`, `ret_5d_ex_idx` (stock minus index from `index.parquet` / `index_df`).
- **Risk-adjusted momentum:** `risk_adj_5d` (`ret_5d / vol_20d`-style with a floor on volatility).
- **Extra cross-sectional ranks:** `ret_1d`, `ret_10d`, `rsi_14`, `close_over_ma20`, `volume_z_20d`, `price_position_20d` (in addition to the original three rank bases).

---

## Practical implications

1. **`features_1_nicholai` vs `features_1`:** There is **no difference** in code paths until `features_1_nicholai.py` is customized; it is a **compat entrypoint** (`--features-module features_1_nicholai`).

2. **Switching orig → `features_1`:** Same data dependencies; more columns; longer effective warmup from rolling windows on the extra series (similar tail to orig for 60d horizons).

3. **Switching → `feature_1_nicholai_extended`:**  
   - Ensure **`download_data`** (or equivalent) populated **`data/index.parquet`** for index features.  
   - Ensure **`prices` include OHLC**; otherwise `build_features` raises.  
   - Expect **more `NaN`/stricter `dropna`** in `training_frame` / `prediction_frame` because of more inputs and `min_periods` on some rollings.

4. **Fair model comparisons:** To claim “extended beats `features_1`”, keep the **same train/eval dates, target, and universe**; only change the feature module (and retrain). Mixed changes (features + hyperparams + post-hoc window pick) confound the comparison.

---

## File references (repo root)

- `features_orig.py`
- `features_1.py`
- `features_1_nicholai.py`
- `feature_1_nicholai_extended.py`
