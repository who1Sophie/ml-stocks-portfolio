# LightGBM walk-forward roll: `features_new` (fixed hparams, top 30)

**Written:** 2026-05-10 09:27:19  

## Command

```bash
python run_lgb_roll_score.py \
  --features-module features_new \
  --n-estimators 300 \
  --max-depth 5 \
  --num-leaves 31 \
  --learning-rate 0.05 \
  --min-child-samples 40 \
  --top-k 30
```

**Notes**

- **20 windows** × **3** index trading days per score window; **step = 7** sessions between window starts.
- First window **2025-09-26 → 2025-09-30**; last **2026-04-22 → 2026-04-24** (defaults: `--roll-end 20260424`).
- Train boundary: supervised rows **date ≤ as-of minus 5 stock sessions** (`FORWARD_HORIZON` from `features_new`); see `train_latest_row_date` in `submissions/lgb_roll/roll_summary.csv`.
- Each window runs **`baseline_lightgbm.py`** with **`--cv-folds 0`** unless overridden (roll driver default).

## Aggregates (excess vs benchmark, % points)

| Metric | Value |
|--------|--------|
| Mean excess | **+1.7070** |
| Std | 3.5798 |
| Min | −4.9786 |
| Max | +8.1839 |
| % windows with excess &gt; 0 | **60.0%** (12 / 20) |

## Aggregates (portfolio / benchmark, % points)

| | Mean | Min | Max |
|--|------|-----|-----|
| Portfolio | +2.1571 | −4.3624 | +10.7239 |
| Benchmark | +0.4502 | −4.0327 | +5.4853 |

## Per-window results

| win | as_of | window | port % | bench % | excess % |
|-----|--------|--------|--------|---------|----------|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | −4.0109 | +0.9677 | −4.9786 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | −3.6611 | −2.4849 | −1.1762 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +10.7239 | +2.7730 | +7.9509 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | −0.5893 | +0.1653 | −0.7546 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | +8.0749 | −0.1090 | +8.1839 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +0.6252 | +2.1656 | −1.5404 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | −1.2076 | +0.8173 | −2.0249 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | +0.8189 | −1.1517 | +1.9706 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +4.3626 | +2.1370 | +2.2256 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +9.7993 | +5.4853 | +4.3140 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +5.4644 | +1.0978 | +4.3666 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +6.9384 | +1.9235 | +5.0149 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | +1.6303 | +1.3570 | +0.2733 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +6.5711 | +0.8059 | +5.7652 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | −4.3624 | −4.0327 | −0.3298 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | +1.5486 | −2.5963 | +4.1449 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | −1.4938 | +0.0983 | −1.5921 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | −3.0514 | −1.0816 | −1.9699 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +2.6110 | +0.9375 | +1.6735 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | +2.3506 | −0.2715 | +2.6221 |

## Output artifacts

- Per-window submissions: `submissions/lgb_roll/submission_lgb_asof_<YYYYMMDD>_win<nn>.csv`
- Summary: `submissions/lgb_roll/roll_summary.csv`
- Aggregates: `submissions/lgb_roll/roll_aggregate.csv`

## Log row

Summary also appended to **`docs/lgb-experiment-runs.csv`** (2026-05-10, `run_lgb_roll_score.py`, `cv_folds=0`). A prior row for **`baseline_lightgbm.py`** + `lgb_new` was repaired (split `return` / `results` CSV fields).

### Typos when invoking the roll driver

Put a **space** between `--learning-rate` and the next flag, e.g. `--learning-rate 0.05 --min-child-samples 40`. A merged token like `0.05--min-child-samples` breaks argument parsing; `run_lgb_roll_score.py` can error early if the rate string contains `--`.
