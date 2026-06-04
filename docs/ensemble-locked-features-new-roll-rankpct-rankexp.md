# Walk-forward: **`features_new`** locked **xgb+lgb+rf** — `uniform_rank_pct` + `rank_exp`, and live-window score of **`uniexp0430.csv`**

**Captured:** `2026-05-10 17:35:04` (filename stamp `2026-05-10_173504`).

## 1. Walk-forward driver

### Command

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py \
  --blend-method uniform_rank_pct \
  --portfolio-weight-scheme rank_exp
```

**Note:** This invocation does **not** set `--portfolio-exp-temperature` on the driver. The subprocess (`ensemble_locked_xgb_lgb_features_new.py`) still receives **`locked_argv()`**, which includes **`--portfolio-exp-temperature`** from that file’s constants (typically **4.0**) unless you also forward e.g. `--portfolio-exp-temperature 5`. To reproduce an older run that used **`tau-5`** explicitly, add that flag to **this** driver’s argv (forwarded **before** the driver’s own flags is not required—extras are forwarded to the ensemble).

Default **`--out-dir`** for this driver: **`submissions/ensemble_locked_xgb_lgb_rf_roll/`**.

Subprocess ensemble: **`ensemble_locked_xgb_lgb_features_new.py`**.

Train/label horizon: **`features_new.FORWARD_HORIZON` = 5** stock sessions (supervised rows with `date ≤` train cut per `train_latest_row_date` in the summary CSV).

### Window geometry

- **20** windows, **5** index sessions per scored window (**4** on the last segment).
- **Step 7** between window starts; **`--roll-end 20260430`** (last span **20260427→20260430**).
- First score window **20251009→20251015**; last **20260427→20260430**.

### Aggregate (% points)

| Metric | Value |
|--------|--------|
| Mean excess vs benchmark | **+0.6079** |
| Std (excess) | **1.8505** |
| Min excess | **−2.5520** |
| Max excess | **+3.3883** |
| % windows excess > 0 | **65.0% (13 / 20)** |
| Portfolio mean | **+1.2944** |
| Portfolio min / max | **−11.4714** / **+7.7663** |
| Benchmark mean | **+0.6865** |
| Benchmark min / max | **−9.0946** / **+5.7434** |

### Per-window summary

Repo-relative root: **`submissions/ensemble_locked_xgb_lgb_rf_roll/`**.

| ix | as_of | train_latest_row_date | window | td | port % | bench % | excess pp |
|:--:|------|------------------------|--------|:--:|-------:|--------:|----------:|
| 0 | 20251009 | 2025-09-24 | 20251009-20251015 | 5 | −0.5316 | −1.5969 | **+1.0653** |
| 1 | 20251020 | 2025-10-13 | 20251020-20251024 | 5 | +5.1383 | +3.4559 | **+1.6824** |
| 2 | 20251029 | 2025-10-22 | 20251029-20251104 | 5 | −1.6941 | −1.7737 | **+0.0795** |
| 3 | 20251107 | 2025-10-31 | 20251107-20251113 | 5 | −0.4048 | +0.1303 | **−0.5351** |
| 4 | 20251118 | 2025-11-11 | 20251118-20251124 | 5 | −7.6158 | −5.0638 | **−2.5520** |
| 5 | 20251127 | 2025-11-20 | 20251127-20251203 | 5 | +0.5328 | +0.4495 | **+0.0832** |
| 6 | 20251208 | 2025-12-01 | 20251208-20251212 | 5 | +2.1430 | +1.0137 | **+1.1293** |
| 7 | 20251217 | 2025-12-10 | 20251217-20251223 | 5 | +4.3896 | +3.6488 | **+0.7408** |
| 8 | 20251226 | 2025-12-19 | 20251226-20260105 | 5 | +2.7132 | +3.2451 | **−0.5319** |
| 9 | 20260108 | 2025-12-30 | 20260108-20260114 | 5 | +7.7663 | +4.4776 | **+3.2887** |
| 10 | 20260119 | 2026-01-12 | 20260119-20260123 | 5 | +3.2397 | +4.3424 | **−1.1026** |
| 11 | 20260128 | 2026-01-21 | 20260128-20260203 | 5 | −0.5259 | −3.0674 | **+2.5415** |
| 12 | 20260206 | 2026-01-30 | 20260206-20260212 | 5 | +4.7629 | +3.4061 | **+1.3569** |
| 13 | 20260225 | 2026-02-10 | 20260225-20260303 | 5 | +1.5199 | −1.3261 | **+2.8460** |
| 14 | 20260306 | 2026-02-27 | 20260306-20260312 | 5 | +2.3501 | +0.6054 | **+1.7447** |
| 15 | 20260317 | 2026-03-10 | 20260317-20260323 | 5 | −11.4714 | −9.0946 | **−2.3768** |
| 16 | 20260326 | 2026-03-19 | 20260326-20260401 | 5 | −2.1312 | −0.2262 | **−1.9050** |
| 17 | 20260407 | 2026-03-30 | 20260407-20260413 | 5 | +4.5352 | +5.7434 | **−1.2082** |
| 18 | 20260416 | 2026-04-09 | 20260416-20260422 | 5 | +6.5518 | +4.1286 | **+2.4232** |
| 19 | 20260427 | 2026-04-20 | 20260427-20260430 | **4** | +4.6205 | +1.2322 | **+3.3883** |

### Artifacts (walk-forward)

- **`submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv`**
- **`submissions/ensemble_locked_xgb_lgb_rf_roll/roll_aggregate.csv`**
- **`submissions/ensemble_locked_xgb_lgb_rf_roll/submission_xgb_lgb_rf_locked_asof_<YYYYMMDD>_win<nn>.csv`**

---

## 2. Live evaluation window (`score_submission.py`)

Separate **static** submission file (not one of the walk-forward CSVs):

```bash
python score_submission.py submissions/uniexp0430.csv --start 20260506 --end 20260508
```

**Printed window:** **2026-05-06** to **2026-05-08** (**3** trading days).

| | % |
|--|--:|
| Portfolio return | **+7.432** |
| Benchmark return | **+4.128** |
| Excess return | **+3.304** |

**Note:** **`uniexp0430`** is a distinct artifact from the walk-forward **`as_of … win19`** submission; document how it was produced (e.g. one-off `ensemble_locked_xgb_lgb_features_new.py` run with matching blend/portfolio flags) if you need strict reproducibility.

---

*Source: user terminal capture, 2026-05-10.*
