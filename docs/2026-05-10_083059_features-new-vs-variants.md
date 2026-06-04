# Comparison: `features_new` vs `features_1` vs `features_1_nic_3days` vs `feature_1_nicholai_extended`

**Written:** 2026-05-10 08:30:59  

**File-name notes**

- **`features_1_nic_3days`** in this repo is a **shim**: `features_1_nic_3days.py` does `from features_nic_3days import *`. All behavior documented below for “Nic 3-day” refers to **`features_nic_3days.py`**.
- The extended module on disk is **`feature_1_nicholai_extended.py`** (no `s` before `_extended`).

---

## Summary table

| | `features_1.py` | `features_nic_3days.py` (via `features_1_nic_3days`) | `feature_1_nicholai_extended.py` | `features_new.py` |
|---|------------------|------------------------------------------------------|-----------------------------------|-------------------|
| **`FEATURE_COLUMNS` count** | 25 | 33 | 42 | 32 |
| **Target** | `target_5d` | **`target_3d`** | `target_5d` | `target_5d` |
| **Forward horizon (days)** | 5 | **3** | 5 | 5 |
| **`build_features(prices)`** | ✓ only `prices` | ✓ only `prices` | `build_features(prices, index_df=None)` | `build_features(prices, index_df=None)` |
| **Needs `open` / `high` / `low`** | no | no | **yes** (raises if missing) | **yes** (raises if missing) |
| **Needs index (`data/index.parquet` or `index_df`)** | no | no | **yes** (for excess returns) | **yes** (for excess returns) |
| **Long return lags** | **yes** (`ret_10d` … `ret_60d`) | **partial** (`ret_10d`, `ret_20d`; **no** `ret_60d`) | **yes** (full long block) | **no** (max cumulative return = **5d**) |
| **Slow trend level** | `close_over_ma60` | **dropped** (no MA60 column) | `close_over_ma60` | **dropped** (uses **`close_over_ma10`** only among MA ratios) |
| **Cross-sectional ranks** | `ret_5d`, `ret_20d`, `vol_20d` | same three bases | nine bases (adds e.g. `ret_1d`, `rsi_14`, …) | eight bases (short-horizon + `ret_5d_ex_idx`) |
| **Extra “sprint / rally” block** | — | **yes** (`dist_from_high_20`, `ma_perfect_order`, `vol_weighted_ret_3d`, `momentum_acceleration`) | — | — |
| **Typical use** | Default extended starter (5d target, close-only) | **3-day** label + momentum tweak set; still mostly **20d** engineering | Rich 5d panel + benchmark + OHLC microstructure | **Short lookbacks** + benchmark + OHLC; **no** long cumulative returns |

---

## Design intent (how they differ conceptually)

### `features_1.py`

- Superset of the course-style baseline: **classic medium/long** predictors (`ret_20d`, `ret_60d`, MA60, 20d volume z-score, `vol_20d`, RSI14) **plus** a **short** block (`ret_2d`/`3d`, MA5/10 distance, MACD 10–20, volume spike, price–volume sync).
- **Single instrument:** close (+ volume, optional turnover). **No** index adjustment.

### `features_nic_3days.py` (**`features_1_nic_3days` entrypoint**)

- **Label change is the big deal:** supervised target is **`target_3d`** / **`FORWARD_HORIZON = 3`**, not 5d — so models trained with this module are aligned to a **shorter** holding-period definition.
- **Removes** the slowest legacy return (`ret_60d`) and **`close_over_ma60`**, but **keeps** `ret_10d`, `ret_20d`, `vol_20d`, 20d volume/turnover stats, and **20d** breakout-style fields (`price_position_20d`, `bb_width_20d`, standard MACD histogram).
- Adds a **“momentum sprint”** quartet: proximity to 20d high, MA stack flag, volume–z scaled 3d return, acceleration.
- Still **close (+ volume)** only — **no** overnight gap / CLV / Amihud / index excess (unlike extended / new).

### `feature_1_nicholai_extended.py`

- **Full 5d-target** panel that **includes** the long-lag `features_1`-style core **and** OHLC + **Amihud**, **index excess returns**, **`risk_adj_5d`**, wider rank set, **20d** window for position/bands/Parkinson (10d in Parkinson variable name is window length), etc.
- **Broadest** and **longest-memory** of the four (60d returns, MA60, 26-period MACD leg, etc.).

### `features_new.py`

- **5d target** like `features_1` / extended, but **deliberately strips long cumulative return lags** (no `ret_10/20/60`) and **avoid MA60**.
- Shortens several windows vs extended / `features_1`: e.g. **`vol_10d`**, **`volume_z_10d`**, **`turnover_ma_10d`**, **`rsi_10`**, **`macd_5_10`**, **10d** high-low position and Bollinger width, **5d** Parkinson window, **5d** Amihud MA.
- Overlaps extended on **ideas** (gap, CLV, HL range, Amihud, index excess, `risk_adj_5d`, ranks) but **not** on the long-horizon return/trend block.
- **Not** the same as Nic-3day: **`features_new` keeps `target_5d`** and does **not** include the sprint-specific columns (`ma_perfect_order`, `vol_weighted_ret_3d`, etc.).

---

## Approximate overlap (not an exact set diff)

- **Shared DNA (all four touch some of this):** short returns (`ret_1d`…), volume normalization/spike/sync, some MA-distance / MACD-family idea, cross-sectional ranks on a subset of momentum/vol axes.
- **`features_1` ∩ `features_nic_3days`:** large; Nic-3day is mostly `features_1` minus `ret_60`/MA60, **plus** breakout/MACD-hist and sprint features, and **different target column/horizon**.
- **`feature_1_nicholai_extended` ∩ `features_new`:** both use **OHLC + index** and share microstructure/liquidity/benchmark-relative themes; **`features_new` is the “short-window subset + no long returns”** relative to extended.
- **Unique to `features_new`:** tight **10d/5d** engineering choices, **`macd_5_10`**, **`rsi_10`**, and **explicit omission** of `ret_10/20/60` / MA60.
- **Unique to `features_nic_3days`:** **`target_3d`**, **`dist_from_high_20`**, **`ma_perfect_order`**, **`vol_weighted_ret_3d`**, **`momentum_acceleration`**.

---

## Practical reminders

1. **Do not mix targets silently:** training with **`features_nic_3days`** optimizes **`target_3d`**; **`features_new` / `features_1` / extended** use **`target_5d`**. Comparison across modules must fix the label or accept a apples/oranges mismatch.
2. **Data dependencies:** switching from `features_1` or Nic-3day to **`features_new`** (or extended) requires OHLC columns in `prices` and a usable **CSI500 benchmark** panel (`index.parquet` or inject `index_df`).
3. **Fair benchmarking:** when comparing model quality, hold **dates, universe, label, and post-processing** fixed; only swap the feature module (or you confound “features” with “horizon” or “pipeline”).

---

## Module paths (repo root)

| Name you used | Primary Python file |
|---------------|---------------------|
| `features_1` | `features_1.py` |
| `features_1_nic_3day(s)` | `features_1_nic_3days.py` → `features_nic_3days.py` |
| `feature_1_nicholai_extended` | `feature_1_nicholai_extended.py` |
| `features_new` | `features_new.py` |
