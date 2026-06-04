# Walk-forward roll: locked **xgb + lgb + rf**, **`features_new`**, five‑session windows (short last window)

**Captured:** **`2026-05-10 14:49:14`** (`2026-05-10_144914`) — timezone not stated for terminal capture.

## Command

_Not captured verbatim._ Representative shape:

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py [--blend-method …] [--portfolio-weight-scheme …] \
  [--out-dir submissions/ensemble_locked_xgb_lgb_rf_roll] …
```

Re-run anchors: default **`--roll-end 20260430`** unless **`--roll-end-latest`**.

## Implicit defaults

- Driver: **`run_ensemble_locked_xgb_lgb_roll_score.py`** — imports **`FEATURE_MODULE_FOR_HORIZON = features_new`** for **`FORWARD_HORIZON`**; default subprocess **`ensemble_locked_xgb_lgb_features_new.py`** implements **xgb+lgb+rf** on **`features_new`** (swap via **`--ensemble-script`** only if needed).
- Per-window filenames match default **`submission_xgb_lgb_rf_locked_asof_<YYYYMMDD>_win<nn>.csv`** under **`submissions/ensemble_locked_xgb_lgb_rf_roll/`** when **`--out-dir`** is left at default or set as above.

## Context

Rolling walk-forward scorer output for **`submissions/ensemble_locked_xgb_lgb_rf_roll/`** per-window CSVs (see Implicit defaults).

Window geometry here: **20** windows, **5** index sessions per score span (**4** on the last segment), **step** **7**, last window **`20260427→20260430`** (ends **`20260430`**).

## Aggregate (% points)

| Metric | Value |
|--------|--------|
| Mean excess vs benchmark | **+0.7524** |
| Std (excess) | **2.2414** |
| Min excess | **-2.6936** |
| Max excess | **+5.3878** |
| % windows excess > 0 | **65.0% (13 / 20)** |
| Portfolio mean | **+1.4389** |
| Portfolio min / max | **-11.4537** / **+7.7107** |
| Benchmark mean | **+0.6865** |
| Benchmark min / max | **-9.0946** / **+5.7434** |

## Per-window summary

Relative artifact roots: **`submissions/ensemble_locked_xgb_lgb_rf_roll/`**.

| ix | as_of | train_latest_row_date | window | td | port % | bench % | excess pp |
|:--:|------|------------------------|--------|:--:|-------:|--------:|----------:|
| 0 | 20251009 | 2025-09-24 | 20251009-20251015 | 5 | -0.8358 | -1.5969 | **+0.7611** |
| 1 | 20251020 | 2025-10-13 | 20251020-20251024 | 5 | +5.3938 | +3.4559 | **+1.9379** |
| 2 | 20251029 | 2025-10-22 | 20251029-20251104 | 5 | -4.4335 | -1.7737 | **-2.6598** |
| 3 | 20251107 | 2025-10-31 | 20251107-20251113 | 5 | -0.1958 | +0.1303 | **-0.3260** |
| 4 | 20251118 | 2025-11-11 | 20251118-20251124 | 5 | -7.7574 | -5.0638 | **-2.6936** |
| 5 | 20251127 | 2025-11-20 | 20251127-20251203 | 5 | +0.6237 | +0.4495 | **+0.1742** |
| 6 | 20251208 | 2025-12-01 | 20251208-20251212 | 5 | +2.8798 | +1.0137 | **+1.8661** |
| 7 | 20251217 | 2025-12-10 | 20251217-20251223 | 5 | +4.9452 | +3.6488 | **+1.2963** |
| 8 | 20251226 | 2025-12-19 | 20251226-20260105 | 5 | +4.3558 | +3.2451 | **+1.1107** |
| 9 | 20260108 | 2025-12-30 | 20260108-20260114 | 5 | +7.7107 | +4.4776 | **+3.2330** |
|10 | 20260119 | 2026-01-12 | 20260119-20260123 | 5 | +3.4158 | +4.3424 | **-0.9266** |
|11 | 20260128 | 2026-01-21 | 20260128-20260203 | 5 | -0.1117 | -3.0674 | **+2.9557** |
|12 | 20260206 | 2026-01-30 | 20260206-20260212 | 5 | +4.8312 | +3.4061 | **+1.4251** |
|13 | 20260225 | 2026-02-10 | 20260225-20260303 | 5 | +1.8533 | -1.3261 | **+3.1794** |
|14 | 20260306 | 2026-02-27 | 20260306-20260312 | 5 | +2.6449 | +0.6054 | **+2.0396** |
|15 | 20260317 | 2026-03-10 | 20260317-20260323 | 5 | -11.4537 | -9.0946 | **-2.3591** |
|16 | 20260326 | 2026-03-19 | 20260326-20260401 | 5 | -2.4875 | -0.2262 | **-2.2613** |
|17 | 20260407 | 2026-03-30 | 20260407-20260413 | 5 | +4.5988 | +5.7434 | **-1.1446** |
|18 | 20260416 | 2026-04-09 | 20260416-20260422 | 5 | +6.1805 | +4.1286 | **+2.0519** |
|19 | 20260427 | 2026-04-20 | 20260427-20260430 | **4** | +6.6200 | +1.2322 | **+5.3878** |

## Artifacts

- **`submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv`**
- **`submissions/ensemble_locked_xgb_lgb_rf_roll/roll_aggregate.csv`**
- **`submissions/ensemble_locked_xgb_lgb_rf_roll/submission_xgb_lgb_rf_locked_asof_<YYYYMMDD>_win<nn>.csv`**

---

*Source: user terminal capture, 2026-05-10.*
