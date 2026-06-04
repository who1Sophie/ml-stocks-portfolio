# Doc-suggested features vs original baseline features

This note compares the **original** tabular feature set (as in `features_orig.py`: momentum, vol, liquidity, MA ratios, RSI, and three cross-sectional ranks) with the **doc-suggested** set implemented in `feature_doc_suggested.py`. Both predict the same supervised target; the difference is which signals the model sees.

## What stays the same

| Item | Detail |
| --- | --- |
| **Target** | `target_5d`: 5 **trading-day** forward **total** return on the **forward-adjusted** close, \((\text{close}_{t+5} / \text{close}_t) - 1\). |
| **Horizon** | `FORWARD_HORIZON = 5` (labels align with the competition baseline). |
| **Core return / risk / style block** | Simple past returns (`ret_1d` … `ret_60d`), 20-day realized vol of daily returns (`vol_20d`), volume z-score and turnover MA, distance of price from 20d/60d moving averages, RSI(14), and **percentile ranks** of `ret_5d`, `ret_20d`, and `vol_20d` **within each date** (values in \([0,1]\)). |

Semantics of the shared columns match the original baseline: same formulas on the stock’s own time series (plus ranks computed on the full cross-section each day).

## What doc-suggested adds (5 columns)

The doc-suggested stack keeps **all original features** and appends **five** columns motivated by `docs/2026-05-01_143000_feature-expansion-ideas.md` (benchmark-relative information and longer-window risk shape):

| Feature | Definition (intuition) |
| --- | --- |
| **`beta_60d`** | Rolling sensitivity of the stock’s **daily** returns to the **index** daily returns over ~60 sessions: \(\text{cov}(r, r_m) / \text{var}(r_m)\) with `min_periods` on the window. Uses `data/index.parquet` (aligned by **calendar date**). |
| **`corr_60d`** | Rolling **correlation** between stock and index **daily** returns over the same style window. Captures “market-linked” co-movement beyond what beta scales. |
| **`vol_60d`** | Longer-window volatility: 60-day standard deviation of **daily** returns (vs `vol_20d`). |
| **`vol_ratio_20_60`** | Ratio `vol_20d / vol_60d` (with safe handling when `vol_60d` is zero): a simple “short vs long” volatility **term structure** proxy. |
| **`drawdown_60d`** | Distance from a **60-day** rolling **high** of close: \(\text{close} / \max_{60}(\text{close}) - 1\) (non-positive: how far below the recent peak). |

These are **not** duplicates of the original set: the original has **no** index series, **no** multi-window vol ratio, and **no** explicit drawdown-from-peak feature.

## Counts

| Set | `#` features in `FEATURE_COLUMNS` |
| --- | ---: |
| Original (`features_orig`) | 14 |
| Doc-suggested (`feature_doc_suggested`) | 19 (= 14 shared + 5 new) |

## Data dependencies

| | Original baseline | Doc-suggested |
| --- | --- | --- |
| **`prices.parquet`** | Needs `date`, `stock_code`, `close`, `volume`; `turnover` optional (if absent, `turnover_ma_20d` is NaN and those rows drop out of `training_frame` unless imputed). | Same minimal columns in `feature_doc_suggested.build_features`. |
| **`index.parquet`** | **Not used** | **Required**: `date`, `close` to build index daily returns for `beta_60d` / `corr_60d`. |

## Why this might help (and when it might not)

- **Index features** (`beta_60d`, `corr_60d`) describe how each name **loads** on the benchmark. The grading metric is **excess vs CSI500**; conditioning on **market sensitivity** can make the model’s task closer to “explain the **idiosyncratic** part of returns,” even though the target is still **total** 5-day return. This is **not** the same as training on excess returns directly.
- **Longer-window vol and drawdown** summarize **regime** (stressed vs calm, off-peak vs at-peak) over a horizon closer to **medium-term risk** than a single `vol_20d`. They can rank names differently than short momentum alone.
- **Costs / risks:** more columns imply **stricter `dropna`** until history is long enough (especially **60-session** windows). Beta/corr need a **clean** index series on the same **trading dates** as stocks. If index alignment is poor, those features add noise.

## Summary

- **Original**: compact **price + volume (+ optional turnover)** panel; **no benchmark**; strong default for speed and simplicity.
- **Doc-suggested**: original block **plus** benchmark **beta/corr** and three **longer-window risk-shape** factors, matching the “priority 1 + 3” story in the feature-expansion note—without pulling in the full extended OHLC / liquidity / excess-return zoo.

For implementation entry points, see `features_orig.py` (original) and `feature_doc_suggested.py` (self-contained doc-suggested pipeline).
