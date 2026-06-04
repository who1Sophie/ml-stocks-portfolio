# XGBoost walk-forward roll: fixed hyperparameters

Experiment write-up: rolling evaluation with `run_xgb_roll_score.py`, same XGBoost hyperparameters on every window (retrain per as-of, no per-window tuning unless you pass tuning flags to `baseline_xgboost.py`).

**Timezone note:** `_160000` in the filename is for sort order under `docs/`; replace with your actual wall time if you keep multiple runs per day.

---

## Command

```bash
python run_xgb_roll_score.py \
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

(Console paste had line breaks inside flags; corrected to the invocations above.)

**Implicit / script context:** `baseline_xgboost` with module **`features`** (train boundary message: supervised rows through **as-of minus 5** stock sessions). Walk-forward geometry: **20** windows, **3** index trading days per score window, **step 7** between window starts; anchor **`--roll-end-latest`**.

---

## Run log (console)

```
>> Walk-forward XGB: 20 windows × 3 trading days (step=7)
   first window 20251010 → 20251014  |  last 20260428 → 20260430
>> Train boundary (baseline_xgboost + features): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

---

## Per-window returns (evaluation windows)

Returns are **percentage points** (e.g. `-5.29` means -5.29%).

| win | as-of   | score window (ISO)       | sessions | portfolio % | benchmark % | excess % |
|----:|---------|---------------------------|---------:|------------:|------------:|---------:|
| 0  | 20251010 | 2025-10-10 → 2025-10-14 | 3 | -9.9777 | -4.6904 | -5.2874 |
| 1  | 20251021 | 2025-10-21 → 2025-10-23 | 3 | +0.0699 | +1.0370 | -0.9671 |
| 2  | 20251030 | 2025-10-30 → 2025-11-03 | 3 | -2.5641 | -1.9699 | -0.5942 |
| 3  | 20251110 | 2025-11-10 → 2025-11-12 | 3 | -3.4284 | -1.1553 | -2.2730 |
| 4  | 20251119 | 2025-11-19 → 2025-11-21 | 3 | -6.0884 | -4.6652 | -1.4232 |
| 5  | 20251128 | 2025-11-28 → 2025-12-02 | 3 | +1.4960 | +1.2806 | +0.2154 |
| 6  | 20251209 | 2025-12-09 → 2025-12-11 | 3 | -2.0281 | -1.2475 | -0.7806 |
| 7  | 20251218 | 2025-12-18 → 2025-12-22 | 3 | +2.2226 | +1.6507 | +0.5718 |
| 8  | 20251229 | 2025-12-29 → 2025-12-31 | 3 | +0.7701 | +0.0903 | +0.6798 |
| 9  | 20260109 | 2026-01-09 → 2026-01-13 | 3 | +0.0087 | +3.1507 | -3.1420 |
| 10 | 20260120 | 2026-01-20 → 2026-01-22 | 3 | -0.9582 | +1.2023 | -2.1605 |
| 11 | 20260129 | 2026-01-29 → 2026-02-02 | 3 | -7.2770 | -6.5586 | -0.7183 |
| 12 | 20260209 | 2026-02-09 → 2026-02-11 | 3 | +3.6570 | +2.2022 | +1.4549 |
| 13 | 20260226 | 2026-02-26 → 2026-03-02 | 3 | +4.0549 | +1.5336 | +2.5213 |
| 14 | 20260309 | 2026-03-09 → 2026-03-11 | 3 | -0.0244 | +0.5143 | -0.5386 |
| 15 | 20260318 | 2026-03-18 → 2026-03-20 | 3 | -2.2454 | -3.1935 | +0.9481 |
| 16 | 20260327 | 2026-03-27 → 2026-03-31 | 3 | -0.0383 | -0.3246 | +0.2863 |
| 17 | 20260408 | 2026-04-08 → 2026-04-10 | 3 | +7.3792 | +5.2602 | +2.1191 |
| 18 | 20260417 | 2026-04-17 → 2026-04-21 | 3 | +3.9523 | +1.1032 | +2.8491 |
| 19 | 20260428 | 2026-04-28 → 2026-04-30 | 3 | -2.1075 | +0.6080 | -2.7155 |

**XGBoost hyperparameters (fixed):** `n_estimators_cap=800`, `learning_rate=0.08`, `max_depth=4`, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1`, `gamma=0`.

---

## Per-window detail (train cutoff and submission path)

| window_ix | as-of   | train_latest_row_date | window (YYYYMMDD) | trading_days | portfolio % | benchmark % | excess % | submission |
|----------:|---------|----------------------|-------------------|-------------:|------------:|------------:|---------:|------------|
| 0 | 20251010 | 2025-09-25 | 20251010-20251014 | 3 | -9.9777 | -4.6904 | -5.2874 | `submissions/xgb_roll/submission_xgb_asof_20251010_win00.csv` |
| 1 | 20251021 | 2025-10-14 | 20251021-20251023 | 3 | 0.0699 | 1.0370 | -0.9671 | `submissions/xgb_roll/submission_xgb_asof_20251021_win01.csv` |
| 2 | 20251030 | 2025-10-23 | 20251030-20251103 | 3 | -2.5641 | -1.9699 | -0.5942 | `submissions/xgb_roll/submission_xgb_asof_20251030_win02.csv` |
| 3 | 20251110 | 2025-11-03 | 20251110-20251112 | 3 | -3.4284 | -1.1553 | -2.2730 | `submissions/xgb_roll/submission_xgb_asof_20251110_win03.csv` |
| 4 | 20251119 | 2025-11-12 | 20251119-20251121 | 3 | -6.0884 | -4.6652 | -1.4232 | `submissions/xgb_roll/submission_xgb_asof_20251119_win04.csv` |
| 5 | 20251128 | 2025-11-21 | 20251128-20251202 | 3 | 1.4960 | 1.2806 | 0.2154 | `submissions/xgb_roll/submission_xgb_asof_20251128_win05.csv` |
| 6 | 20251209 | 2025-12-02 | 20251209-20251211 | 3 | -2.0281 | -1.2475 | -0.7806 | `submissions/xgb_roll/submission_xgb_asof_20251209_win06.csv` |
| 7 | 20251218 | 2025-12-11 | 20251218-20251222 | 3 | 2.2226 | 1.6507 | 0.5718 | `submissions/xgb_roll/submission_xgb_asof_20251218_win07.csv` |
| 8 | 20251229 | 2025-12-22 | 20251229-20251231 | 3 | 0.7701 | 0.0903 | 0.6798 | `submissions/xgb_roll/submission_xgb_asof_20251229_win08.csv` |
| 9 | 20260109 | 2025-12-31 | 20260109-20260113 | 3 | 0.0087 | 3.1507 | -3.1420 | `submissions/xgb_roll/submission_xgb_asof_20260109_win09.csv` |
| 10 | 20260120 | 2026-01-13 | 20260120-20260122 | 3 | -0.9582 | 1.2023 | -2.1605 | `submissions/xgb_roll/submission_xgb_asof_20260120_win10.csv` |
| 11 | 20260129 | 2026-01-22 | 20260129-20260202 | 3 | -7.2770 | -6.5586 | -0.7183 | `submissions/xgb_roll/submission_xgb_asof_20260129_win11.csv` |
| 12 | 20260209 | 2026-02-02 | 20260209-20260211 | 3 | 3.6570 | 2.2022 | 1.4549 | `submissions/xgb_roll/submission_xgb_asof_20260209_win12.csv` |
| 13 | 20260226 | 2026-02-11 | 20260226-20260302 | 3 | 4.0549 | 1.5336 | 2.5213 | `submissions/xgb_roll/submission_xgb_asof_20260226_win13.csv` |
| 14 | 20260309 | 2026-03-02 | 20260309-20260311 | 3 | -0.0244 | 0.5143 | -0.5386 | `submissions/xgb_roll/submission_xgb_asof_20260309_win14.csv` |
| 15 | 20260318 | 2026-03-11 | 20260318-20260320 | 3 | -2.2454 | -3.1935 | 0.9481 | `submissions/xgb_roll/submission_xgb_asof_20260318_win15.csv` |
| 16 | 20260327 | 2026-03-20 | 20260327-20260331 | 3 | -0.0383 | -0.3246 | 0.2863 | `submissions/xgb_roll/submission_xgb_asof_20260327_win16.csv` |
| 17 | 20260408 | 2026-03-31 | 20260408-20260410 | 3 | 7.3792 | 5.2602 | 2.1191 | `submissions/xgb_roll/submission_xgb_asof_20260408_win17.csv` |
| 18 | 20260417 | 2026-04-10 | 20260417-20260421 | 3 | 3.9523 | 1.1032 | 2.8491 | `submissions/xgb_roll/submission_xgb_asof_20260417_win18.csv` |
| 19 | 20260428 | 2026-04-21 | 20260428-20260430 | 3 | -2.1075 | 0.6080 | -2.7155 | `submissions/xgb_roll/submission_xgb_asof_20260428_win19.csv` |

---

## Aggregates (percentage points)

**Excess vs CSI500 (benchmark)**

- mean: **-0.4477**
- std: **2.0346**
- min: **-5.2874**
- max: **+2.8491**
- windows with excess greater than zero: **45.0%** (9 / 20)

**Portfolio and benchmark (level returns over the same windows)**

- portfolio: mean **-0.6563**, min **-9.9777**, max **+7.3792**
- benchmark: mean **-0.2086**, min **-6.5586**, max **+5.2602**

---

## Outputs

| File | Role |
|------|------|
| `submissions/xgb_roll/roll_summary.csv` | Per-window table from this run |
| `submissions/xgb_roll/roll_aggregate.csv` | One-row roll aggregates |
| `submissions/xgb_roll/submission_xgb_asof_*.csv` | Portfolio weights per window |

---

*Source: user-captured terminal output from `run_xgb_roll_score.py`.*
