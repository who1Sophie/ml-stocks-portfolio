# CSI500 Stock Selection (Spring 2026)

Machine-learning pipeline for the **CSI500 stock selection competition** on **A-share** listed stocks: predict **five-session forward returns** from public OHLCV and index data, then build a **long-only, fully invested** portfolio over the CSI500 universe for short live evaluation windows.

**Author:** Sophie Zhao (`wz2995`) · **Course project** · Full write-up: [`REPORT.md`](REPORT.md)

---

## What this repository contains

This repo is the **reproducible submission** for the competition: feature engineering, model training and tuning scripts, **locked ensemble** recipes, walk-forward evaluation drivers, and experiment logs. Gradescope portfolios live under `submissions/` (see report for which CSVs were uploaded).

| Piece | Role |
| --- | --- |
| **`features_new.py`** | Final **43**-column feature panel (A-share OHLCV + CSI500 index `000905`) |
| **Tree baselines** | `baseline_xgboost.py`, `baseline_lightgbm.py`, `baseline_randomforest.py` (+ `tune_bsl_xgboost.py`) |
| **Other baselines** | `baseline_mlp.py`, `baseline_ridge.py` (explored; not in final ensemble) |
| **Ensemble** | `baseline_ensemble_uniform.py` + locked wrappers e.g. **`ensemble_locked_xgb_lgb_features_new.py`** |
| **Walk-forward** | `self tests/emsemble/run_ensemble_locked_xgb_lgb_roll_score.py` (orchestrates locked ensemble + `score_submission.py`) |
| **Utilities** | `download_data.py`, `validate_submission.py`, `score_submission.py` |
| **Documentation** | [`REPORT.md`](REPORT.md), `docs/experiment-runs.csv`, dated notes under `docs/` |

---

## Approach (summary)

**Problem.** Cross-sectional regression on **A-share** CSI500 names at each decision date \(t\): features use information through the close on \(t\); the label is the **5-trading-day forward return** on forward-adjusted close (`target_5d`). Portfolios rank stocks by predicted return and allocate weight among the top names (30 stocks, 10% cap per name).

**Features (`features_new.py`).** Built in stages from the course starter panel → **`features_1`** → **`feature_1_nicholai_extended`** (OHLCV structure, Amihud liquidity, index **excess returns**, cross-sectional ranks) → **`features_new`** (adds medium-horizon excess returns and risk-shape: `ret_10d_ex_idx`, `ret_20d_ex_idx`, `dd_20d`, `vol_ratio_20_60`). No fundamentals or alternative text data—only course **prices** + **index** parquet.

**Models.** Trained and compared **XGBoost**, **LightGBM**, **MLP**, **linear (Ridge/ElasticNet)**, and **Random Forest**. Hyperparameters were chosen with **staged grid search** (not purely greedy coordinate updates), using **embargoed time-series CV** (typically **5–8** folds, **10** validation days, **5**-day embargo vs the 5-session label). Trials are scored by **mean validation rank IC** (Spearman vs `target_5d`), with fold **std** as a stability tie-break.

**Final ensemble.** **XGB + LightGBM + Random Forest** on **`features_new`**, blended with **uniform z-score** normalization across members (rank-percentile variants tested in rolls). **MLP and linear legs were dropped** after walk-forward evidence: they were weak or unstable relative to trees. Portfolio weights inside the top-30 bucket use **`rank_squared`** / **`rank_exp`** schemes (concentrate on the strongest predicted names).

**Evaluation beyond validation IC.** **Walk-forward rolling tests** retrain on data strictly before each window, then score realized portfolio and index returns over many short windows (e.g. **20** windows × **5** sessions, step **7** trading days). Configurations were chosen jointly from **validation IC** and **rolling return** behavior—not IC alone.

---

## Quickstart

**Requirements:** Python **≥ 3.10**, dependencies in `requirements.txt`.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download market data (first run is slow — ~10 min for full history)
python download_data.py --start 20250101 --end 20260421

# 3. Inspect the final feature column list
python features_new.py --show-columns

# 4. Produce a portfolio with the locked final ensemble (edit AS_OF / OUT_PATH in the script or pass CLI flags)
python ensemble_locked_xgb_lgb_features_new.py --as-of 20260430 \
  --out submissions/my_portfolio.csv

# 5. Validate competition constraints before any upload
python validate_submission.py submissions/my_portfolio.csv

# 6. (Optional) Score a realized window locally
python score_submission.py submissions/my_portfolio.csv --start 20260506 --end 20260508
```

**Refresh data** before a new submission deadline:

```bash
python download_data.py --update --end 20260510
```

**Walk-forward roll** (orchestrates the locked ensemble per window; writes `roll_summary.csv` / `roll_aggregate.csv`):

```bash
python "self tests/emsemble/run_ensemble_locked_xgb_lgb_roll_score.py" \
  --blend-method uniform_rank_pct \
  --portfolio-weight-scheme rank_exp
```

**Starter XGBoost pipeline** (course starter features):

```bash
python baseline_xgboost.py --out submissions/starter_xgb.csv
python validate_submission.py submissions/starter_xgb.csv
```

---

## Data layout

`download_data.py` writes under `./data/`:

| File | Contents |
| --- | --- |
| `constituents.csv` | CSI500 **A-share** members (`stock_code`, `stock_name`, `as_of_date`) |
| `prices.parquet` | Daily OHLCV per A-share stock; **`close`** is forward-adjusted (qfq) |
| `index.parquet` | CSI500 index **000905** |

**Note:** The effective universe is often **499** names (one constituent omitted when price history is unavailable via akshare). Only codes in `constituents.csv` are valid in submissions.

---

## Portfolio rules (competition)

All constraints are enforced by `validate_submission.py`:

| Rule | Value |
| --- | --- |
| Universe | Current CSI500 per `data/constituents.csv` |
| Minimum holdings (weight > 0) | **30** |
| Maximum weight per stock | **10%** |
| Weights | Non-negative, sum **1.0 ± 1e-4** |

Submission CSV format:

```text
stock_code,weight
000001,0.0333
600000,0.0250
```

---

## Reproducibility & integrity

- **Seeds / knobs:** Locked hyperparameters and paths are defined at the top of scripts such as `ensemble_locked_xgb_lgb_features_new.py`; experiment rows are logged in `docs/experiment-runs.csv` and model-specific CSVs under `docs/`.
- **External data:** Only the public course snapshot plus akshare downloads documented above; no proprietary datasets.
- **Generative AI:** **Cursor Agent** (coding, refactors, report drafting) and **Google Gemini** (brainstorming, explanations). Modeling choices, runs, and submissions were verified locally.
- **Acknowledgements:** Course materials and cited third-party code; informal market discussion with friends (consultation only).

For methodology, experiment tables, analysis, and example walk-forward code citations, see **[`REPORT.md`](REPORT.md)**.
