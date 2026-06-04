# Linear model: `features_new` + ElasticNet (walk-forward roll + submission)

**Written:** 2026-05-10 09:15:07  

## Chosen hyperparameters (CV on 8 folds)

| Field | Value |
|--------|--------|
| Estimator | `elasticnet` |
| `alpha` | `0.001` |
| `l1_ratio` | `0.2` |
| `scaler` | `robust` |
| CV mean rank IC | **0.0087** |
| CV std (across folds) | **0.0778** |

**Per-fold rank IC**

| Fold | Rank IC |
|------|---------|
| 1/8 | 0.0423 |
| 2/8 | 0.0811 |
| 3/8 | −0.1420 |
| 4/8 | 0.0239 |
| 5/8 | 0.0126 |
| 6/8 | 0.0772 |
| 7/8 | 0.0483 |
| 8/8 | −0.0735 |

## Submission build (refit)

- **Script:** `baseline_ridge.py` (same stack as other linear rows in `docs/linear-experiment-runs.csv`).
- **Features module:** `features_new`.
- **As-of:** 2026-04-30.
- **Universe:** 499 stocks scored; **30** long names.
- **Output:** `submissions/linear_new.csv`.

## Live-style score (held-out window)

Command (from log):

```text
python score_submission.py submissions/linear_new.csv --start 20260506 --end 20260508
```

| | % |
|--|--|
| Portfolio | +5.357 |
| Benchmark | +4.128 |
| **Excess** | **+1.229** |

*(3 trading days: 2026-05-06 → 2026-05-08.)*

## Walk-forward roll: `run_linear_roll_score.py`

Command (from log):

```text
python run_linear_roll_score.py \
  --features-module features_new \
  --estimator elasticnet \
  --scaler robust \
  --alphas 0.001 \
  --l1-ratios 0.2 \
  --as-of 20260430
```

**Design:** 20 windows × **3** trading days (step **7**); `cv_folds=0` per window; train boundary uses supervised rows with `date ≤ as_of − 5` stock sessions (see script output `train_latest_row_date`).

### Aggregate excess vs benchmark (% points)

| Metric | Value |
|--------|--------|
| Mean | **+0.9636** |
| Std | 2.7028 |
| Min | −3.2586 |
| Max | +5.9689 |
| % windows with excess &gt; 0 | **60.0%** (12 / 20) |

### Aggregate portfolio / benchmark (% points)

| | Mean | Min | Max |
|--|------|-----|-----|
| Portfolio | +1.4138 | −3.5592 | +10.7822 |
| Benchmark | +0.4502 | −4.0327 | +5.4853 |

### Per-window summary

Outputs live under `submissions/linear_roll/submission_ridge_asof_<YYYYMMDD>_win<nn>.csv` (naming comes from the roll script).

| win | as_of | window | port % | bench % | excess % |
|-----|--------|--------|--------|---------|----------|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | −0.7562 | +0.9677 | −1.7239 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | −3.5592 | −2.4849 | −1.0743 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +7.5199 | +2.7730 | +4.7469 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | +0.9234 | +0.1653 | +0.7581 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | +5.2112 | −0.1090 | +5.3203 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +3.1716 | +2.1656 | +1.0060 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | −0.8678 | +0.8173 | −1.6851 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | −1.2505 | −1.1517 | −0.0988 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +1.8436 | +2.1370 | −0.2933 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +10.7822 | +5.4853 | +5.2969 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +4.2566 | +1.0978 | +3.1588 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +7.8924 | +1.9235 | +5.9689 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | −1.9016 | +1.3570 | −3.2586 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +1.5210 | +0.8059 | +0.7151 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | −3.4007 | −4.0327 | +0.6320 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | −1.0384 | −2.5963 | +1.5579 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | −2.1239 | +0.0983 | −2.2222 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | −2.5794 | −1.0816 | −1.4978 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +1.1607 | +0.9375 | +0.2232 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | +1.4707 | −0.2715 | +1.7421 |

## Row log

Also appended to **`docs/linear-experiment-runs.csv`** (2026-05-10 row) with the same parameters, fold ICs, `linear_new.csv` path, and roll aggregates in the `notes` field.
