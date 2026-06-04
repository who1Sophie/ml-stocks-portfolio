# Random forest walk-forward roll (20 windows, `feature_1_nicholai_extended`)

## Command

The driver appends **`--as-of <window start>`** for each subprocess **after** forwarded argv, so a trailing **`--as-of 20260430`** does not replace the walk-forward `--as-of` dates.

**As typed:**

```bash
python run_rf_roll_score.py --features-module feature_1_nicholai_extended --as-of 20260430
```

**Recommended reproduction** (same forest defaults and roll anchor, no stray `--as-of`):

```bash
python run_rf_roll_score.py --features-module feature_1_nicholai_extended
```

(Tree counts and structure come from **`run_rf_roll_score.py`** defaults unless you override — see [Implicit defaults](#implicit-defaults).)

## Implicit defaults

| Item | Value |
|------|--------|
| Roll anchor | **Default `--roll-end 20260424`** — not **`--roll-end-latest`** (last score window ends 2026‑04‑24) |
| Windows | 20 × 3 **index** sessions, step 7 |
| Inner CV | **`--cv-folds 0`** (single tail holdout per window when a grid is used) |
| Forest (driver defaults) | **`n_estimators=600`**, **`max_depth=12`**, **`min_samples_leaf=20`** (plus **`baseline_randomforest.py`** defaults for split, `max_features`, bootstrap, `max_samples`, `n_jobs`, …) |
| Per-window baseline | **`baseline_randomforest.py`** |

## Run banner (excerpt)

```text
>> Walk-forward random forest: 20 windows × 3 trading days (step=7); cv-folds=0; trees n=600 depth=12 leaf=20
   first window 20250926 → 20250930  |  last 20260422 → 20260424
>> Train boundary (baseline_randomforest + feature_1_nicholai_extended): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

## Per-window results (percentage points)

Returns and excess are **percentage points** from **`score_submission.score_window`** (portfolio / benchmark / excess vs CSI500 over each window).

| win | as_of | score window | portfolio % | benchmark % | excess % |
|----:|--------|----------------|------------:|------------:|----------:|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | +0.6272 | +0.9677 | -0.3405 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | -1.9460 | -2.4849 | +0.5389 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +7.4771 | +2.7730 | +4.7041 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | +0.0780 | +0.1653 | -0.0873 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | +2.0144 | -0.1090 | +2.1234 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +1.7386 | +2.1656 | -0.4269 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | -0.1574 | +0.8173 | -0.9747 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | +1.4921 | -1.1517 | +2.6438 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +3.6852 | +2.1370 | +1.5483 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +14.1499 | +5.4853 | +8.6646 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +3.3975 | +1.0978 | +2.2997 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +6.0855 | +1.9235 | +4.1620 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | -0.0513 | +1.3570 | -1.4083 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +4.0362 | +0.8059 | +3.2303 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | -4.7356 | -4.0327 | -0.7029 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | -2.2522 | -2.5963 | +0.3441 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | -1.4869 | +0.0983 | -1.5852 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | -0.5150 | -1.0816 | +0.5666 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +2.6548 | +0.9375 | +1.7173 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | +2.2353 | -0.2715 | +2.5068 |

Per-window CSVs live under **`submissions/rf_roll/`** as `submission_rf_asof_<YYYYMMDD>_win<NN>.csv`.

## Aggregates

**Excess vs benchmark (% points)**

- mean: **+1.4762**
- std: **2.4791**
- min: **-1.5852**
- max: **+8.6646**
- **% windows with excess > 0: 65.0% (13 / 20)**

**Portfolio / benchmark (% points)**

- portfolio: mean **+1.9264**, min **-4.7356**, max **+14.1499**
- benchmark: mean **+0.4502**, min **-4.0327**, max **+5.4853**

## Outputs

- **`submissions/rf_roll/roll_summary.csv`**
- **`submissions/rf_roll/roll_aggregate.csv`**
- **`submissions/rf_roll/submission_rf_asof_*.csv`**

## Notes

- Benchmark paths match the paired **LightGBM / XGB** rolls on the same **`feature_1_nicholai_extended`** geometry (**default `--roll-end 20260424`**).
- Indexed in **`docs/experiment-runs.csv`**.

---

*Source: user-captured terminal output, 2026-05-10.*
