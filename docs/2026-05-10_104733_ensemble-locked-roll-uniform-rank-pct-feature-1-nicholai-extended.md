# Ensemble locked roll (`xgb+lgb+rf+lin`, `uniform_rank_pct`) + live **`score_submission`**

**Captured:** **`2026-05-10 10:47:33`** (`2026-05-10_104733`)

## Commands

**Single CSV (frozen `as-of` submission)**

```bash
python score_submission.py submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv \
  --start 20260506 --end 20260508
```

**Walk-forward ensemble driver** (`subprocess` → `ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py`; blend forwarded):

```bash
python run_ensemble_uniform_locked_roll_score.py --blend-method uniform_rank_pct
```

## Live window (**2026-05-06 → 2026-05-08**, 3 index sessions)

From `score_submission` on **`submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv`**:

| | % |
|--|--|
| Portfolio | **+5.585** |
| Benchmark | **+4.128** |
| Excess vs CSI500 | **+1.457** |

*(An earlier note in `docs/experiment-runs.csv` cited **+6.013%** / excess **+1.885%** on the same path; reconcile by re-running `score_submission` on the exact CSV revision in git.)*

## Walk-forward geometry (printed banner)

```text
>> Walk-forward ensemble (locked xgb+lgb+rf+lin, feature_1_nicholai_extended): 20 windows × 3 trading days (step=7)
   first window 20250926 → 20250930  |  last 20260422 → 20260424
```

- **Roll anchor:** default **`--roll-end 20260424`** (aligned with sibling XGB/LGB/RF Nicholai extended rolls).

## Aggregate roll metrics (**% points**, vs benchmark per window)

| Metric | Value |
|--------|--------|
| Mean excess | **+0.4476** |
| Std | **2.3970** |
| Min excess | **-3.0820** |
| Max excess | **+4.9190** |
| % windows excess > 0 | **55.0% (11 / 20)** |
| Portfolio mean | **+0.8977** |
| Portfolio min / max | **-6.5291** / **+10.4043** |
| Benchmark mean | **+0.4502** |
| Benchmark min / max | **-4.0327** / **+5.4853** |

## Per-window table (percentage points)

| win | as_of | score window | portfolio | benchmark | excess |
|---:|------|----------------|----------:|-----------:|-------:|
| 00 | 20250926 | 2025-09-26 → 2025-09-30 | -2.1142 | +0.9677 | -3.0820 |
| 01 | 20251015 | 2025-10-15 → 2025-10-17 | -3.0543 | -2.4849 | -0.5694 |
| 02 | 20251024 | 2025-10-24 → 2025-10-28 | +7.2415 | +2.7730 | +4.4685 |
| 03 | 20251104 | 2025-11-04 → 2025-11-06 | +0.3365 | +0.1653 | +0.1712 |
| 04 | 20251113 | 2025-11-13 → 2025-11-17 | -0.6112 | -0.1090 | -0.5021 |
| 05 | 20251124 | 2025-11-24 → 2025-11-26 | +1.6962 | +2.1656 | -0.4694 |
| 06 | 20251203 | 2025-12-03 → 2025-12-05 | -1.1599 | +0.8173 | -1.9771 |
| 07 | 20251212 | 2025-12-12 → 2025-12-16 | -0.2702 | -1.1517 | +0.8815 |
| 08 | 20251223 | 2025-12-23 → 2025-12-25 | +2.3745 | +2.1370 | +0.2375 |
| 09 | 20260105 | 2026-01-05 → 2026-01-07 | +10.4043 | +5.4853 | +4.9190 |
| 10 | 20260114 | 2026-01-14 → 2026-01-16 | +3.6833 | +1.0978 | +2.5855 |
| 11 | 20260123 | 2026-01-23 → 2026-01-27 | +2.8257 | +1.9235 | +0.9022 |
| 12 | 20260203 | 2026-02-03 → 2026-02-05 | +1.7276 | +1.3570 | +0.3706 |
| 13 | 20260212 | 2026-02-12 → 2026-02-24 | +5.2202 | +0.8059 | +4.4143 |
| 14 | 20260303 | 2026-03-03 → 2026-03-05 | -6.5291 | -4.0327 | -2.4964 |
| 15 | 20260312 | 2026-03-12 → 2026-03-16 | -5.0493 | -2.5963 | -2.4530 |
| 16 | 20260323 | 2026-03-23 → 2026-03-25 | -1.4407 | +0.0983 | -1.5390 |
| 17 | 20260401 | 2026-04-01 → 2026-04-03 | -2.3138 | -1.0816 | -1.2322 |
| 18 | 20260413 | 2026-04-13 → 2026-04-15 | +2.2784 | +0.9375 | +1.3409 |
| 19 | 20260422 | 2026-04-22 → 2026-04-24 | +2.7092 | -0.2715 | +2.9807 |

## Artifacts

- Per-window portfolios: **`submissions/ensemble_locked_roll/submission_ensemble_locked_asof_<YYYYMMDD>_win<nn>.csv`**
- **`submissions/ensemble_locked_roll/roll_summary.csv`**
- **`submissions/ensemble_locked_roll/roll_aggregate.csv`**

---

*Source: user terminal capture, 2026-05-10.*
