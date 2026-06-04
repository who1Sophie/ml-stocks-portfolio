# XGBoost walk-forward roll (20 windows, `feature_1_nicholai_extended`)

## Command

```bash
python run_xgb_roll_score.py \
  --features-module feature_1_nicholai_extended \
  --n-estimators 800 \
  --max-depth 7 \
  --learning-rate 0.03 \
  --subsample 0.8 \
  --colsample-bytree 0.8 \
  --min-child-weight 10 \
  --reg-lambda 1.0 \
  --early-stopping-rounds 30 \
  --top-k 30
```

## Implicit defaults

| Item | Value |
|------|--------|
| Windows | 20 |
| Window length | 3 **index** trading sessions |
| Step between starts | 7 index sessions |
| Roll anchor | **Default `--roll-end 20260424`** (`run_xgb_roll_score.py`; *not* `--roll-end-latest`) — last score window ends 2026-04-24 |
| Per-window baseline | `baseline_xgboost.py`; train label boundary = supervised rows with `date ≤` as-of minus `FORWARD_HORIZON` (5) **stock** sessions |

## Run banner (excerpt)

```text
>> Walk-forward XGB: 20 windows × 3 trading days (step=7)
   first window 20250926 → 20250930  |  last 20260422 → 20260424
>> Train boundary (baseline_xgboost + feature_1_nicholai_extended): supervised rows date ≤ as-of minus 5 stock sessions; see train_latest_row_date in the summary CSV.
```

## Per-window results (percentage points)

Returns and excess are **percentage points** as printed by `score_submission.score_window` (portfolio / benchmark / excess vs CSI500 index over each window).

| win | as_of | score window | portfolio % | benchmark % | excess % |
|----|--------|----------------|------------|-------------|----------|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | -1.6901 | +0.9677 | -2.6578 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | -3.2338 | -2.4849 | -0.7489 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +5.0209 | +2.7730 | +2.2479 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | -0.5763 | +0.1653 | -0.7416 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | -0.7667 | -0.1090 | -0.6577 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +0.7966 | +2.1656 | -1.3689 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | -0.1473 | +0.8173 | -0.9646 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | +3.1856 | -1.1517 | +4.3373 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +3.2395 | +2.1370 | +1.1025 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +11.5707 | +5.4853 | +6.0854 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +2.8886 | +1.0978 | +1.7908 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +3.8172 | +1.9235 | +1.8937 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | -0.9657 | +1.3570 | -2.3226 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +3.7604 | +0.8059 | +2.9545 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | -5.8910 | -4.0327 | -1.8583 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | -0.3879 | -2.5963 | +2.2085 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | -0.7586 | +0.0983 | -0.8569 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | +0.2965 | -1.0816 | +1.3780 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +3.3159 | +0.9375 | +2.3784 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | -0.5146 | -0.2715 | -0.2431 |

Per-window submission CSVs live under `submissions/xgb_roll/` as `submission_xgb_asof_<YYYYMMDD>_win<NN>.csv`.

## Aggregates (script output)

**Excess vs benchmark (% points)**

- mean: **+0.6978**
- std: **2.3100**
- min: **-2.6578**
- max: **+6.0854**
- **% windows with excess > 0: 50.0% (10 / 20)**

**Portfolio / benchmark (% points)**

- portfolio: mean **+1.1480**, min **-5.8910**, max **+11.5707**
- benchmark: mean **+0.4502**, min **-4.0327**, max **+5.4853**

## Outputs (repo-relative)

- `submissions/xgb_roll/roll_summary.csv` — one row per window with `train_latest_row_date`, paths, excess, etc.
- `submissions/xgb_roll/roll_aggregate.csv` — single-row aggregate summary
- `submissions/xgb_roll/submission_xgb_asof_*.csv` — per-window portfolios

## Notes

- Same **index-calendar** window layout as `run_mlp_roll_score.py` / `run_lgb_roll_score.py` (deterministic).
- Omit a standalone **`--as-of`** on the roll driver: each window trains with `--as-of` set by `run_xgb_roll_score.py` after forwarded flags, so extra `--as-of` tokens are misleading in the reproduced command line.
- For a tabular index row, see **`docs/experiment-runs.csv`** (appended).

---

*Source: user-captured terminal output, 2026-05-10.*
