# LightGBM walk-forward roll (20 windows, `feature_1_nicholai_extended`, top‑30)

## Command

The driver appends **`--as-of <window start>`** for each subprocess **after** forwarded argv, so a trailing **`--as-of 20260430`** does not replace the walk-forward `--as-of` dates.

**As typed:**

```bash
python run_lgb_roll_score.py --features-module feature_1_nicholai_extended --n-estimators 800 \
  --max-depth 5 --num-leaves 31 --learning-rate 0.05 --min-child-samples 50 --top-k 30 \
  --as-of 20260430
```

**Recommended reproduction** (same hyperparameters and roll anchor, no stray `--as-of`):

```bash
python run_lgb_roll_score.py \
  --features-module feature_1_nicholai_extended \
  --n-estimators 800 \
  --max-depth 5 \
  --num-leaves 31 \
  --learning-rate 0.05 \
  --min-child-samples 50 \
  --top-k 30
```

## Implicit defaults

| Item | Value |
|------|--------|
| Roll anchor | **Default `--roll-end 20260424`**—not **`--roll-end-latest`** (`run_lgb_roll_score.py`; last score window ends 2026‑04‑24) |
| Windows | 20 |
| Window length | 3 **index** sessions |
| Step | 7 index sessions |
| Per-window baseline | **`baseline_lightgbm.py`** with **`--cv-folds 0`** unless overridden |

## Run banner (excerpt)

```text
>> Walk-forward LightGBM: 20 windows × 3 trading days (step=7)
   first window 20250926 → 20250930  |  last 20260422 → 20260424
>> Train boundary (baseline_lightgbm + feature_1_nicholai_extended): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

## Per-window results (percentage points)

Returns and excess are **percentage points** from **`score_submission.score_window`** (portfolio / benchmark / excess vs CSI500 over each window).

| win | as_of | score window | portfolio % | benchmark % | excess % |
|----:|--------|----------------|------------:|------------:|----------:|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | -0.8653 | +0.9677 | -1.8330 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | -2.8887 | -2.4849 | -0.4038 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +6.9853 | +2.7730 | +4.2123 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | -0.4975 | +0.1653 | -0.6628 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | +0.9137 | -0.1090 | +1.0227 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +1.6215 | +2.1656 | -0.5441 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | -0.4603 | +0.8173 | -1.2776 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | +2.3823 | -1.1517 | +3.5341 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +4.8379 | +2.1370 | +2.7009 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +15.1600 | +5.4853 | +9.6748 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +0.3077 | +1.0978 | -0.7900 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +1.5069 | +1.9235 | -0.4167 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | +4.9295 | +1.3570 | +3.5725 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +7.4401 | +0.8059 | +6.6342 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | -6.5958 | -4.0327 | -2.5631 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | -2.7223 | -2.5963 | -0.1259 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | -0.9904 | +0.0983 | -1.0887 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | -1.1482 | -1.0816 | -0.0666 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +4.0178 | +0.9375 | +3.0803 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | -0.0480 | -0.2715 | +0.2234 |

Per-window CSVs live under **`submissions/lgb_roll/`** as `submission_lgb_asof_<YYYYMMDD>_win<NN>.csv`.

## Aggregates

**Excess vs benchmark (% points)**

- mean: **+1.2441**
- std: **3.0949**
- min: **-2.5631**
- max: **+9.6748**
- **% windows with excess > 0: 45.0% (9 / 20)**

**Portfolio / benchmark (% points)**

- portfolio: mean **+1.6943**, min **-6.5958**, max **+15.1600**
- benchmark: mean **+0.4502**, min **-4.0327**, max **+5.4853**

## Outputs

- **`submissions/lgb_roll/roll_summary.csv`**
- **`submissions/lgb_roll/roll_aggregate.csv`**
- **`submissions/lgb_roll/submission_lgb_asof_*.csv`**

## Notes

- **Same index-window layout** as the paired XGB roll on `feature_1_nicholai_extended` (**`docs/2026-05-10_164530_xgb-roll-feature-1-nicholai-extended.md`**): benchmark paths match window‑for‑window.
- Indexed in **`docs/experiment-runs.csv`**.

---

*Source: user-captured terminal output, 2026-05-10.*
