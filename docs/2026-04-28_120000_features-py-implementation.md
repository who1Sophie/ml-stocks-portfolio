# `features.py` — implementation reference

This document walks through **`features.py`** as implemented in the CSI500 baseline: inputs, formulas, grouping behavior, helper frames for training versus prediction, and how it ties to competition data (**forward-adjusted** `close` per `MEMORY.md`).

## Role in the pipeline

`features.py` turns a **long-format price table** (one row per `(date, stock_code)`) into a **panel** of numeric features plus a supervised **target**. Baseline scripts (`baseline_xgboost.py`, etc.) consume:

- **`FEATURE_COLUMNS`** — model inputs  
- **`TARGET_COLUMN`** — label for supervised learning (`target_5d`)

Extending the model means adding columns in-code and appending names to **`FEATURE_COLUMNS`**.

## Module constants

| Name | Value | Meaning |
|------|-------|---------|
| `FEATURE_COLUMNS` | 14 names | Exported list consumed downstream; must stay in sync with computed columns |
| `TARGET_COLUMN` | `target_5d` | 5-day forward return label |
| `FORWARD_HORIZON` | `5` | Trading days ahead for target |

Forward return is \( \mathrm{close}(t+5) / \mathrm{close}(t) - 1 \), implemented via `shift(-5)` so it aligns row \(t\) with information through \(t\) and outcome through \(t+5\).

## `_per_stock_features(df)`

Applied **within each `stock_code`** after `sort_values("date")`. All rolling and `pct_change` operations are therefore **within-ticker**, not mixing dates across stocks.

### Return features

- **`ret_*d`** — `close.pct_change(k)` for `k ∈ {1, 5, 10, 20, 60}`. Uses consecutive rows in sort order (= trading-bar spacing for this dataset).

### Volatility

- **`vol_20d`** — 20-period rolling sample standard deviation of **`ret_1d`** (`rolling(20).std()`).

### Volume

- **`volume_z_20d`** — \((\text{volume} - \mu_{20}) / \sigma_{20}\) over rolling 20 rows. Zero \(\sigma\) is replaced by `nan` before division so undefined z-scores do not silently become infinity.

### Turnover

- **`turnover_ma_20d`** — 20-period mean of **`turnover`** if that column exists; otherwise the column is set to **`nan`** (still listed in `FEATURE_COLUMNS`, so those rows typically drop out of **`training_frame`** / **`prediction_frame`** unless you fill/impute elsewhere).

### Price vs moving average

- **`close_over_ma20`**, **`close_over_ma60`** — `close / rolling_mean(k) - 1` (fractional distance above/below MA).

### RSI (14)

Classic Wilder-style construction on this codebase’s **`close`**:

1. **`delta`** = first difference of `close`  
2. **`up`** = rolling 14-period mean of `max(delta, 0)`  
3. **`down`** = rolling 14-period mean of `max(-delta, 0)`; zeros in **`down`** are replaced by `nan` before ratio to avoid \(0/0\)  
4. **`rs`** = `up / down`  
5. **`rsi_14`** = `100 - 100 / (1 + rs)`

If your comparison tool uses a different RSI variant (SMMA smoothing), values may differ slightly.

### Target

- **`target_5d`** — `close.shift(-FORWARD_HORIZON) / close - 1.0`  

 Rows in the **last 5 trading days** per ticker have no forward price and get **`nan`** targets; **`training_frame`** drops those automatically via `dropna` on **`TARGET_COLUMN`**.

## `_cross_sectional_ranks(panel)`

For each **`date`**, percentile rank (**`pct=True`**) with **`method='average'`** for:

- `ret_5d` → **`ret_5d_rank`**
- `ret_20d` → **`ret_20d_rank`**
- `vol_20d` → **`vol_20d_rank`**

Ranks are in **approximately \([0, 1]\)** (`pct=True` average ranks divided by cohort size — standard pandas behavior).

## `build_features(prices)`

1. Validates required columns: **`date`**, **`stock_code`**, **`close`**, **`volume`**.  
2. Converts **`date`** to `datetime`.  
3. **`groupby('stock_code')`** then **`apply(_per_stock_features)`**  

   **Pandas compatibility:** On **pandas ≥ 2.2**, `apply(..., include_groups=False)` avoids redundant group key columns inside the chunk. On **older pandas**, a **`TypeError`** branch runs `apply` without that argument and **resets index** differently so **`stock_code`** is still reconstructed.

4. Applies **`_cross_sectional_ranks`** on the full panel (cross-section requires all names on each date).

**Note:** `build_features` **does not drop** rows with **`nan`** features; callers slice with **`training_frame`** / **`prediction_frame`**. Warm-up windows (especially **60-day** momentum) imply long **`nan`** runs at each ticker’s history start.

## `training_frame(panel, min_date=None, max_date=None)`

Keeps rows where **every** entry in **`FEATURE_COLUMNS`** and **`TARGET_COLUMN`** is non-null, then optionally filters by **`[min_date, max_date]`**. This both removes warm-up **`nan`**s and excludes rows without a realizable **`target_5d`**.

Use this for **fitting** scalers/models and supervised evaluation.

## `prediction_frame(panel, as_of=None)`

Selects **`date == as_of`** (default: **latest date in panel**). Drops rows missing **any** feature in **`FEATURE_COLUMNS`**. **`TARGET_COLUMN`** is not required — used for submission-style scoring where the future return is unknown.

Ensure **`as_of`** is the decision date aligned with **no leakage**: features must use only information available at **`as_of`**.

## Sanity checks suggested after edits

1. **`build_features`** on `data/prices.parquet`; confirm column count and **`FEATURE_COLUMNS`** match.  
2. One ticker: plot **`ret_*`** and **`target_5d`** lag vs **`close`** to verify alignment.  
3. One calendar date: cross-section of ranks in **[0, 1]** and no duplicated-date bugs after groupby/reset_index.

---

**Related:** `docs/2026-04-27_200725_feature-engineering-guide.md` (same feature table + extension checklist); `MEMORY.md` (data meanings and lookahead pitfalls).
