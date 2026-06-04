# XGBoost walk-forward roll: `features_orig`, fixed hyperparameters

Experiment write-up: rolling evaluation with `run_xgb_roll_score.py` and **`--features-module features_orig`**, same XGBoost hyperparameters every window (retrain per as-of).

**Timezone note:** `_170000` is for sort order under `docs/`; adjust if you log runs by actual wall time.

---

## Command

```bash
python run_xgb_roll_score.py \
  --features-module features_orig \
  --roll-end-latest \
  --learning-rate 0.08 \
  --max-depth 4 \
  --n-estimators 800 \
  --min-child-weight 10 \
  --subsample 0.8 \
  --colsample-bytree 0.8 \
  --reg-lambda 1 \
  --gamma 0
```

**Implicit / script context:** train boundary uses **`features_orig`** and **as-of minus 5** stock sessions for supervised rows. Geometry: **20** windows, **3** index trading days per score window, **step 7**; anchor **`--roll-end-latest`** (first window **20251010 → 20251014**, last **20260428 → 20260430**).

---

## Run log (console)

```
>> Walk-forward XGB: 20 windows × 3 trading days (step=7)
   first window 20251010 → 20251014  |  last 20260428 → 20260430
>> Train boundary (baseline_xgboost + features_orig): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

**Fixed XGBoost settings:** `n_estimators_cap=800`, `learning_rate=0.08`, `max_depth=4`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1`, `gamma=0`.

---

## Per-window returns (evaluation windows)

Returns are **percentage points**.

| win | as-of   | score window (ISO)       | sessions | portfolio % | benchmark % | excess % |
|----:|---------|--------------------------|---------:|------------:|------------:|---------:|
| 0  | 20251010 | 2025-10-10 → 2025-10-14 | 3 | -9.2644 | -4.6904 | -4.5740 |
| 1  | 20251021 | 2025-10-21 → 2025-10-23 | 3 | +0.4815 | +1.0370 | -0.5555 |
| 2  | 20251030 | 2025-10-30 → 2025-11-03 | 3 | -4.2577 | -1.9699 | -2.2878 |
| 3  | 20251110 | 2025-11-10 → 2025-11-12 | 3 | -2.6552 | -1.1553 | -1.4999 |
| 4  | 20251119 | 2025-11-19 → 2025-11-21 | 3 | -5.9906 | -4.6652 | -1.3254 |
| 5  | 20251128 | 2025-11-28 → 2025-12-02 | 3 | +2.1212 | +1.2806 | +0.8406 |
| 6  | 20251209 | 2025-12-09 → 2025-12-11 | 3 | -1.7923 | -1.2475 | -0.5448 |
| 7  | 20251218 | 2025-12-18 → 2025-12-22 | 3 | +2.4515 | +1.6507 | +0.8007 |
| 8  | 20251229 | 2025-12-29 → 2025-12-31 | 3 | +2.1290 | +0.0903 | +2.0387 |
| 9  | 20260109 | 2026-01-09 → 2026-01-13 | 3 | +0.2118 | +3.1507 | -2.9390 |
| 10 | 20260120 | 2026-01-20 → 2026-01-22 | 3 | +0.7780 | +1.2023 | -0.4243 |
| 11 | 20260129 | 2026-01-29 → 2026-02-02 | 3 | -5.8432 | -6.5586 | +0.7154 |
| 12 | 20260209 | 2026-02-09 → 2026-02-11 | 3 | +5.1353 | +2.2022 | +2.9331 |
| 13 | 20260226 | 2026-02-26 → 2026-03-02 | 3 | +4.3003 | +1.5336 | +2.7667 |
| 14 | 20260309 | 2026-03-09 → 2026-03-11 | 3 | -0.7425 | +0.5143 | -1.2568 |
| 15 | 20260318 | 2026-03-18 → 2026-03-20 | 3 | -5.5078 | -3.1935 | -2.3144 |
| 16 | 20260327 | 2026-03-27 → 2026-03-31 | 3 | +0.1413 | -0.3246 | +0.4659 |
| 17 | 20260408 | 2026-04-08 → 2026-04-10 | 3 | +5.4527 | +5.2602 | +0.1925 |
| 18 | 20260417 | 2026-04-17 → 2026-04-21 | 3 | +5.2266 | +1.1032 | +4.1233 |
| 19 | 20260428 | 2026-04-28 → 2026-04-30 | 3 | -1.1043 | +0.6080 | -1.7123 |

---

## Per-window detail (train cutoff and submission path)

| window_ix | as-of   | train_latest_row_date | window (YYYYMMDD) | trading_days | portfolio % | benchmark % | excess % | submission |
|----------:|---------|----------------------|-------------------|-------------:|------------:|------------:|---------:|------------|
| 0 | 20251010 | 2025-09-25 | 20251010-20251014 | 3 | -9.2644 | -4.6904 | -4.5740 | `submissions/xgb_roll/submission_xgb_asof_20251010_win00.csv` |
| 1 | 20251021 | 2025-10-14 | 20251021-20251023 | 3 | 0.4815 | 1.0370 | -0.5555 | `submissions/xgb_roll/submission_xgb_asof_20251021_win01.csv` |
| 2 | 20251030 | 2025-10-23 | 20251030-20251103 | 3 | -4.2577 | -1.9699 | -2.2878 | `submissions/xgb_roll/submission_xgb_asof_20251030_win02.csv` |
| 3 | 20251110 | 2025-11-03 | 20251110-20251112 | 3 | -2.6552 | -1.1553 | -1.4999 | `submissions/xgb_roll/submission_xgb_asof_20251110_win03.csv` |
| 4 | 20251119 | 2025-11-12 | 20251119-20251121 | 3 | -5.9906 | -4.6652 | -1.3254 | `submissions/xgb_roll/submission_xgb_asof_20251119_win04.csv` |
| 5 | 20251128 | 2025-11-21 | 20251128-20251202 | 3 | 2.1212 | 1.2806 | 0.8406 | `submissions/xgb_roll/submission_xgb_asof_20251128_win05.csv` |
| 6 | 20251209 | 2025-12-02 | 20251209-20251211 | 3 | -1.7923 | -1.2475 | -0.5448 | `submissions/xgb_roll/submission_xgb_asof_20251209_win06.csv` |
| 7 | 20251218 | 2025-12-11 | 20251218-20251222 | 3 | 2.4515 | 1.6507 | 0.8007 | `submissions/xgb_roll/submission_xgb_asof_20251218_win07.csv` |
| 8 | 20251229 | 2025-12-22 | 20251229-20251231 | 3 | 2.1290 | 0.0903 | 2.0387 | `submissions/xgb_roll/submission_xgb_asof_20251229_win08.csv` |
| 9 | 20260109 | 2025-12-31 | 20260109-20260113 | 3 | 0.2118 | 3.1507 | -2.9390 | `submissions/xgb_roll/submission_xgb_asof_20260109_win09.csv` |
| 10 | 20260120 | 2026-01-13 | 20260120-20260122 | 3 | 0.7780 | 1.2023 | -0.4243 | `submissions/xgb_roll/submission_xgb_asof_20260120_win10.csv` |
| 11 | 20260129 | 2026-01-22 | 20260129-20260202 | 3 | -5.8432 | -6.5586 | 0.7154 | `submissions/xgb_roll/submission_xgb_asof_20260129_win11.csv` |
| 12 | 20260209 | 2026-02-02 | 20260209-20260211 | 3 | 5.1353 | 2.2022 | 2.9331 | `submissions/xgb_roll/submission_xgb_asof_20260209_win12.csv` |
| 13 | 20260226 | 2026-02-11 | 20260226-20260302 | 3 | 4.3003 | 1.5336 | 2.7667 | `submissions/xgb_roll/submission_xgb_asof_20260226_win13.csv` |
| 14 | 20260309 | 2026-03-02 | 20260309-20260311 | 3 | -0.7425 | 0.5143 | -1.2568 | `submissions/xgb_roll/submission_xgb_asof_20260309_win14.csv` |
| 15 | 20260318 | 2026-03-11 | 20260318-20260320 | 3 | -5.5078 | -3.1935 | -2.3144 | `submissions/xgb_roll/submission_xgb_asof_20260318_win15.csv` |
| 16 | 20260327 | 2026-03-20 | 20260327-20260331 | 3 | 0.1413 | -0.3246 | 0.4659 | `submissions/xgb_roll/submission_xgb_asof_20260327_win16.csv` |
| 17 | 20260408 | 2026-03-31 | 20260408-20260410 | 3 | 5.4527 | 5.2602 | 0.1925 | `submissions/xgb_roll/submission_xgb_asof_20260408_win17.csv` |
| 18 | 20260417 | 2026-04-10 | 20260417-20260421 | 3 | 5.2266 | 1.1032 | 4.1233 | `submissions/xgb_roll/submission_xgb_asof_20260417_win18.csv` |
| 19 | 20260428 | 2026-04-21 | 20260428-20260430 | 3 | -1.1043 | 0.6080 | -1.7123 | `submissions/xgb_roll/submission_xgb_asof_20260428_win19.csv` |

---

## Aggregates (percentage points)

**Excess vs CSI500 (benchmark)**

- mean: **-0.2279**
- std: **2.1514**
- min: **-4.5740**
- max: **+4.1233**
- windows with positive excess: **45.0%** (9 / 20)

**Portfolio and benchmark**

- portfolio: mean **-0.4364**, min **-9.2644**, max **+5.4527**
- benchmark: mean **-0.2086**, min **-6.5586**, max **+5.2602**

---

## Outputs

| File | Role |
|------|------|
| `submissions/xgb_roll/roll_summary.csv` | Per-window table |
| `submissions/xgb_roll/roll_aggregate.csv` | Roll aggregates (one row) |
| `submissions/xgb_roll/submission_xgb_asof_*.csv` | Weights per window |

---

*Source: user-captured terminal output from `run_xgb_roll_score.py`.*
