# LightGBM walk-forward roll (20 windows, lr=0.04)

## Command

```bash
python run_lgb_roll_score.py --roll-end-latest \
  --learning-rate 0.04 \
  --max-depth 5 \
  --num-leaves 31 \
  --n-estimators 800 \
  --min-child-samples 50
```

## Implicit defaults

| Item | Value |
|------|--------|
| Feature module | `features_1` (baseline LightGBM default) |
| Windows | 20 |
| Window length | 3 **index** trading sessions |
| Step between starts | 7 index sessions |
| Roll anchor | `--roll-end-latest` (last window ends on last index date in `data/index.parquet`) |
| Per-window baseline | `baseline_lightgbm.py` with **`--cv-folds 0`** (injected by `run_lgb_roll_score.py` unless overridden) |
| Train label boundary | Supervised rows with `date ≤` as-of minus `FORWARD_HORIZON` (5) **stock** sessions — same geometry as MLP/XGB rolls |

## Run banner (excerpt)

```text
>> Walk-forward LightGBM: 20 windows × 3 trading days (step=7)
   first window 20251010 → 20251014  |  last 20260428 → 20260430
>> Train boundary (baseline_lightgbm + features_1): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

## Per-window results (percentage points)

Returns and excess are **percentage points** as printed by `score_submission.score_window` (portfolio / benchmark / excess vs CSI500 index over each window).

| win | as_of | score window | portfolio % | benchmark % | excess % |
|----|--------|--------------|------------|-------------|----------|
| 00 | 20251010 | 2025-10-10 → 2025-10-14 | -9.0413 | -4.6904 | -4.3509 |
| 01 | 20251021 | 2025-10-21 → 2025-10-23 | -0.4325 | +1.0370 | -1.4695 |
| 02 | 20251030 | 2025-10-30 → 2025-11-03 | -4.5472 | -1.9699 | -2.5773 |
| 03 | 20251110 | 2025-11-10 → 2025-11-12 | -3.3051 | -1.1553 | -2.1498 |
| 04 | 20251119 | 2025-11-19 → 2025-11-21 | -6.8440 | -4.6652 | -2.1788 |
| 05 | 20251128 | 2025-11-28 → 2025-12-02 | +1.1103 | +1.2806 | -0.1702 |
| 06 | 20251209 | 2025-12-09 → 2025-12-11 | -2.0645 | -1.2475 | -0.8170 |
| 07 | 20251218 | 2025-12-18 → 2025-12-22 | +1.4064 | +1.6507 | -0.2444 |
| 08 | 20251229 | 2025-12-29 → 2025-12-31 | -0.2465 | +0.0903 | -0.3368 |
| 09 | 20260109 | 2026-01-09 → 2026-01-13 | +0.8235 | +3.1507 | -2.3272 |
| 10 | 20260120 | 2026-01-20 → 2026-01-22 | -0.8106 | +1.2023 | -2.0129 |
| 11 | 20260129 | 2026-01-29 → 2026-02-02 | -7.9843 | -6.5586 | -1.4257 |
| 12 | 20260209 | 2026-02-09 → 2026-02-11 | +2.2887 | +2.2022 | +0.0865 |
| 13 | 20260226 | 2026-02-26 → 2026-03-02 | +2.4595 | +1.5336 | +0.9260 |
| 14 | 20260309 | 2026-03-09 → 2026-03-11 | +0.3152 | +0.5143 | -0.1991 |
| 15 | 20260318 | 2026-03-18 → 2026-03-20 | -3.3274 | -3.1935 | -0.1339 |
| 16 | 20260327 | 2026-03-27 → 2026-03-31 | -3.0292 | -0.3246 | -2.7046 |
| 17 | 20260408 | 2026-04-08 → 2026-04-10 | +10.4139 | +5.2602 | +5.1537 |
| 18 | 20260417 | 2026-04-17 → 2026-04-21 | +5.8410 | +1.1032 | +4.7378 |
| 19 | 20260428 | 2026-04-28 → 2026-04-30 | -1.5941 | +0.6080 | -2.2021 |

Per-window submission CSVs live under `submissions/lgb_roll/` as `submission_lgb_asof_<YYYYMMDD>_win<NN>.csv`.

## Aggregates (script output)

**Excess vs benchmark (% points)**

- mean: **-0.7198**
- std: **2.3079**
- min: **-4.3509**
- max: **+5.1537**
- **% windows with excess > 0: 20.0% (4 / 20)**

**Portfolio / benchmark (% points)**

- portfolio: mean **-0.9284**, min **-9.0413**, max **+10.4139**
- benchmark: mean **-0.2086**, min **-6.5586**, max **+5.2602**

## Outputs (repo-relative)

- `submissions/lgb_roll/roll_summary.csv` — one row per window with `train_latest_row_date`, paths, excess, etc.
- `submissions/lgb_roll/roll_aggregate.csv` — single-row aggregate summary
- `submissions/lgb_roll/submission_lgb_asof_*.csv` — per-window portfolios

## Notes

- Same **index-calendar** window layout as `run_mlp_roll_score.py` / `run_xgb_roll_score.py` (deterministic; not sampled).
- For tabular knobs + short comparison pointer, see **`docs/experiment-runs.csv`** (appended row for this run).
- **Context:** On the same window geometry, an earlier logged MLP roll (`docs/experiment-runs.csv`, 2026-05-04) reported mean excess **+0.58** pp and **70%** windows positive — different model and hyperparameters; not a controlled A/B unless XGB/LGB are aligned on data version, `cv-folds`, and tuning budget.

---

*Source: user-captured terminal output, 2026-05-06.*
