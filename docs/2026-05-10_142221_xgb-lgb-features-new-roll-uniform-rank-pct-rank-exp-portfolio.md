# Walk-forward roll: locked **xgb+lgb**, **`features_new`**, **`uniform_rank_pct`** + **`rank_exp`** weights

**Captured:** **`2026-05-10 14:22:21`** (`2026-05-10_142221`)

## Command

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py \
  --blend-method uniform_rank_pct \
  --portfolio-weight-scheme rank_exp \
  --portfolio-exp-temperature 5
```

Forwarded flags apply to **`ensemble_locked_xgb_lgb_features_new.py`** subprocesses (**`features_new`** for both arms; active column groups default from **`FEATURES_NEW_GROUPS`** at import unless you export it beforehand).

Default **`--ensemble-script`**: **`ensemble_locked_xgb_lgb_features_new.py`**. Default **`--out-dir`**: **`submissions/ensemble_locked_xgb_lgb_roll/`**.

## Printed geometry (banner)

>> Walk-forward tree ensemble (locked xgb+lgb, features_new): 20 windows × 5 (last window 4; last_window_trading_days in build_roll_runs) trading days between starts (step=7)  
>> first window 20251009 → 20251015  |  last 20260427 → 20260430  
>> Train boundary: supervised rows date ≤ as-of minus **5** stock sessions; see **`train_latest_row_date`** in **`roll_summary.csv`**.  
>> Subprocess: **ensemble_locked_xgb_lgb_features_new.py**

## Aggregate (% points vs benchmark per window)

| Metric | Value |
|--------|--------|
| Mean excess | **+0.9478** |
| Std | **2.7229** |
| Min excess | **-3.5943** |
| Max excess | **+7.4463** |
| % windows excess > 0 | **50.0% (10 / 20)** |
| Portfolio mean | **+1.6343** |
| Portfolio min / max | **-11.5650** / **+10.6914** |
| Benchmark mean | **+0.6865** |
| Benchmark min / max | **-9.0946** / **+5.7434** |

## Per-window table

| win | as_of | score span | sess | portfolio % | benchmark % | excess pp |
|:---:|:------|:-----------|:---:|:----------:|:------------:|:---------:|
| 00 | 20251009 | 2025-10-09 → 2025-10-15 | 5 | +2.5890 | -1.5969 | **+4.1859** |
| 01 | 20251020 | 2025-10-20 → 2025-10-24 | 5 | +4.9283 | +3.4559 | **+1.4724** |
| 02 | 20251029 | 2025-10-29 → 2025-11-04 | 5 | -1.0876 | -1.7737 | **+0.6861** |
| 03 | 20251107 | 2025-11-07 → 2025-11-13 | 5 | -0.3976 | +0.1303 | **-0.5279** |
| 04 | 20251118 | 2025-11-18 → 2025-11-24 | 5 | -8.6581 | -5.0638 | **-3.5943** |
| 05 | 20251127 | 2025-11-27 → 2025-12-03 | 5 | +0.1928 | +0.4495 | **-0.2567** |
| 06 | 20251208 | 2025-12-08 → 2025-12-12 | 5 | +2.9687 | +1.0137 | **+1.9550** |
| 07 | 20251217 | 2025-12-17 → 2025-12-23 | 5 | +3.4502 | +3.6488 | **-0.1987** |
| 08 | 20251226 | 2025-12-26 → 2026-01-05 | 5 | +10.6914 | +3.2451 | **+7.4463** |
| 09 | 20260108 | 2026-01-08 → 2026-01-14 | 5 | +3.1340 | +4.4776 | **-1.3436** |
| 10 | 20260119 | 2026-01-19 → 2026-01-23 | 5 | +3.7389 | +4.3424 | **-0.6034** |
| 11 | 20260128 | 2026-01-28 → 2026-02-03 | 5 | +0.2870 | -3.0674 | **+3.3544** |
| 12 | 20260206 | 2026-02-06 → 2026-02-12 | 5 | +5.7497 | +3.4061 | **+2.3437** |
| 13 | 20260225 | 2026-02-25 → 2026-03-03 | 5 | +2.5435 | -1.3261 | **+3.8696** |
| 14 | 20260306 | 2026-03-06 → 2026-03-12 | 5 | +2.3562 | +0.6054 | **+1.7508** |
| 15 | 20260317 | 2026-03-17 → 2026-03-23 | 5 | -11.5650 | -9.0946 | **-2.4704** |
| 16 | 20260326 | 2026-03-26 → 2026-04-01 | 5 | -1.9195 | -0.2262 | **-1.6933** |
| 17 | 20260407 | 2026-04-07 → 2026-04-13 | 5 | +4.1667 | +5.7434 | **-1.5766** |
| 18 | 20260416 | 2026-04-16 → 2026-04-22 | 5 | +8.3342 | +4.1286 | **+4.2056** |
| 19 | 20260427 | 2026-04-27 → 2026-04-30 | 4 | +1.1829 | +1.2322 | **-0.0493** |

## Artifacts

- **`submissions/ensemble_locked_xgb_lgb_roll/roll_summary.csv`**
- **`submissions/ensemble_locked_xgb_lgb_roll/roll_aggregate.csv`**
- **`submissions/ensemble_locked_xgb_lgb_roll/submission_xgb_lgb_locked_asof_<YYYYMMDD>_win<nn>.csv`**

---

*Source: user terminal capture, 2026-05-10.*
