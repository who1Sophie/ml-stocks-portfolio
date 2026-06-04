# CSI500 Stock Selection Competition (Spring 2026)

## Table of contents

- [0. Intro](#0-intro)
  - [Timeline](#timeline)
- [1. Factors](#1-factors-25-of-report--what-signals-and-why)
  - [1.1 Final feature stack — `features_new.py`](#11-final-feature-stack--features_newpy)
  - [1.2 Problem and prediction target](#12-problem-and-prediction-target)
  - [1.3 First draft — `features_1` vs `features_orig`](#13-first-draft--features_1-vs-features_orig-features_orig)
  - [1.4 Second draft — `feature_1_nicholai_extended` vs `features_1`](#14-second-draft--feature_1_nicholai_extended-vs-features_1)
  - [1.5 Other experiments and why we froze `features_new`](#15-other-experiments-and-why-we-froze-features_new)
  - [1.6 Preprocessing and leakage discipline](#16-preprocessing-and-leakage-discipline)
  - [1.7 Feature selection](#17-feature-selection)
- [2. Models](#2-models--how-i-trained-and-built-the-portfolio)
  - [2.1 XGBoost](#21-xgboost--baseline_xgboostpy-and-tune_bsl_xgboostpy)
  - [2.2 LightGBM](#22-lightgbm--baseline_lightgbmpy)
  - [2.3 MLP](#23-mlp--baseline_mlppy)
  - [2.4 Ridge / ElasticNet / Huber](#24-ridge--elasticnet--huber--baseline_ridgepy)
  - [2.5 Random Forest](#25-random-forest--baseline_randomforestpy)
  - [2.6 Ensemble](#26-ensemble--baseline_ensemble_uniformpy-and-locked-ensemble_locked_py)
  - [2.7 Walk-forward evaluation](#27-walk-forward-evaluation--run_roll_scorepy)
- [3. Results](#3-results--held-out-performance-vs-baseline)
  - [3.0 How I selected configurations](#30-how-i-selected-configurations)
  - [3.1 Metrics](#31-metrics)
  - [3.2 Experiment log](#32-experiment-log)
  - [3.3 Example Implementation](#33-example-implementation)
- [4. Analysis](#4-analysis--what-worked-what-failed-why)
  - [4.1 What worked (including which features mattered)](#41-what-worked-including-which-features-mattered)
  - [4.2 Why grid tuning instead of coordinate-wise search](#42-why-grid-staged--cartesian-tuning-instead-of-coordinate-wise-search)
  - [4.3 Why MLP underperformed trees; linear vs trees](#43-why-mlp-underperformed-trees-here-linear-vs-trees-why-the-final-ensemble-dropped-linear-and-mlp)
  - [4.4 Blend choice (uniform) vs IC-concentrated mixing](#44-blend-choice-uniform-vs-ic-concentrated-mixing)
  - [4.5 Portfolio weights: `rank_exp`, temperature, roll evidence](#45-portfolio-weights-rank_exp-temperature-and-roll-evidence)
- [5. Integrity & reproducibility](#5-integrity--reproducibility-brief-but-required)

---

## 0. Intro

- Sophie Zhao, wz2995, 2026-05-11
- **Highlights**: I built multiple features and models including xgboost, lightgbm, mlp, linear and random forest. I tuned with **grid search** rather than purely greedy coordinate-wise updates. **Embargoed time-series cross-validation** (**5–8** folds) selects configurations by **mean validation rank IC**, with **standard deviation across folds** as a stability check (sometimes skip inner CV to save compute on large roll batches). For robustness I added **rolling evaluation** with twenty **3- and 5-trading-day** return windows, the returns of each window are calculated by the weights trained from data strictly up to the day before window starts. I also advanced each window start by **seven trading days**.

### Timeline

1. **(Apr 23):** Tuned XGBoost with **time-series CV** (often **5–8** folds). Validation = **10 trading days** + **5-day embargo** vs the 5-session label; roll / backtests often **end in late April 2026** (exact holdout depends on script).
2. **(late Apr–early May):** First custom factor panel; **`baseline_mlp`** with **grid / sweep** tuning. **Submission 1:** MLP + **`features_1`**.
3. **(early May):** **LightGBM**, **Ridge / ElasticNet**, **Random Forest**; **`feature_1_nicholai_extended`**.
4. **(after Sub 1):** **`features_new.py`**; **XGB + LGB + RF** ensembles with **uniform z-score**, **simplex** (MSE / IC), **rank-percentile** blends, and portfolio schemes (e.g. **rank_exp**). **Trees** usually beat **MLP** on holdout IC; blends often **drop or down-weight MLP**.

---

## 1. Factors  — *what signals and why*

### 1.1 Final feature stack — `features_new.py`

Submission emsemble uses **`features_new.py`**: **43** numeric inputs from CSI500 OHLCV in `data/prices.parquet` and **`000905`** levels in `data/index.parquet`. Before this final version, I tried multiple feature combinations, including  **`features_1`**, **`feature_1_nicholai_extended.py`** and **`features_2`**.

The final version **`features_new.py`** is later built upon the previous versions. While building the projects I tried different features and model many times, so that's why some models set **`features_1`** as default coded. In my **final emsemble**, I locked features_new ensemble explicitly sets FEAT = "features_new" and threads it through --xgb-features, --lgb-features, --rf-features.

**Pipeline.** **`build_features(prices, index_df)`**:

1. **`feature_1_nicholai_extended.build_features`** — full **extended** Nicholai panel (§1.4 vs **`features_1`**).
2. **`long_relative`**: **`ret_10d_ex_idx`**, **`ret_20d_ex_idx`** (stock 10d/20d return minus index same-horizon return, date-aligned).
3. **`risk_shape`**, per **`stock_code`**: **`dd_20d`** = `close / rolling_max_20(close) − 1`; **`vol_ratio_20_60`** = `std(ret_1d, 20) / (std(ret_1d, 60) + ε)`.

**Groups:** ordered union of **`extended`**, **`long_relative`**, **`risk_shape`**. Toggle with env **`FEATURES_NEW_GROUPS`**; **`python features_new.py --show-columns`** prints the resolved list.

Apart from the  **`features_orig.py`** (**`features.py`**) defined **14** inputs  **`ret_1d` … `ret_60d`**, **`vol_20d`**, **`volume_z_20d`**, **`turnover_ma_20d`**, **`close_over_ma20`**, **`close_over_ma60`**, **`rsi_14`**, **`ret_5d_rank`, `ret_20d_rank`, `vol_20d_rank`**, this table lists the **29** additional names in default **`features_new`** (definitions + **5-session** rationale).

| Feature | Definition (at close \(t\), unless noted) | Why it helps a **5-session-ahead** target |
| --- | --- | --- |
| `ret_2d`, `ret_3d` | 2d and 3d **simple** returns on adjusted close. | Captures **very recent** drift or **micro reversal** that often still matters **within the same week** as the label. |
| `dist_from_ma5`, `dist_from_ma10` | `close / MA_k − 1` for \(k \in \{5,10\}\). | **Short** moving-average stretch—complements **`close_over_ma20/60`** for **near-term** mean reversion vs continuation. |
| `macd_10_20` | Fast **EMA(10) − EMA(20)** on close. | Simple **trend strength** gauge with **week-scale** responsiveness. |
| `vol_spike_ratio` | Volume vs its **5d** mean (spike detector). | Flags **attention shocks** that may carry into **multi-day** drift or liquidity events. |
| `price_vol_sync` | Indicator: **up day** and **volume up** vs prior day. | **Confirmation** of buying pressure; cross-sectionally ranks **conviction** into the close. |
| `macd_hist` | **MACD line − signal** (12/26/9-style histogram in extended code). | **Acceleration** of trend—orthogonal to level momentum over a **few** days. |
| `price_position_20d` | Where close sits in the **20d** high–low range \([0,1]\). | **Range breakout / compression** positioning ahead of the next week. |
| `bb_width_20d` | Normalized **Bollinger** width (20d). | **Volatility compression / expansion** setup readable over **days**, not months. |
| `clv_1d` | **Close location value**: \((\text{close}−\text{low})/(\text{high}−\text{low})\). | **Intraday** buy/sell **pressure** into the close; overnight follow-through context. |
| `hl_range_pct` | \((\text{high}−\text{low})/\text{close}\). | **Daily trading range** intensity; scales **range-based** risk with price level. |
| `overnight_gap_1d` | **Open / prior close − 1**. | Separates **overnight** repricing from **session** drift—useful when gaps drive **weekly** outcomes. |
| `parkinson_var_10d` | **Parkinson** variance estimator from **10d** of high/low. | Range-based **vol** that can differ from close-to-close **`vol_20d`** when gaps/wicks dominate. |
| `amihud_1d` | Absolute **`ret_1d`** divided by **`amount`**, with **`price × volume`** as fallback when **`amount`** is missing (denominator clipped with **`ε`** in code). | **Illiquidity / impact** proxy for **capacity** and noise in **next-week** realized returns. |
| `amihud_ma10` | **10d** mean of Amihud. | **Smoothed** stress vs **one-day** spikes. |
| `ret_1d_ex_idx`, `ret_5d_ex_idx` | Stock **1d / 5d** return **minus** CSI500 **same-horizon** return (date-aligned). | Direct **active return** vs the benchmark—the object aligned with **excess-return** scoring. |
| `ret_10d_ex_idx`, `ret_20d_ex_idx` | Stock **10d / 20d** return minus index **same** horizon (`features_new` **only**). | **Medium-horizon** **idiosyncratic** trend vs beta; lines up with **weekly** positioning beyond **1d/5d** noise. |
| `risk_adj_5d` | `ret_5d / vol_20d` (**Sharpe-like** scalar). | Separates **direction** from **recent risk**—stabilizes cross-sectional comparisons for a **5d** label. |
| `dd_20d` | `close / \max_{20d}(\text{close}) − 1` (**drawdown** vs trailing high). | **Local peak-anchored** stress; interacts with reversal vs **continuation** over **days**. |
| `vol_ratio_20_60` | `std_20(r_{1d}) / (std_60(r_{1d}) + ε)`. | **Short vs long** vol ratio—**regime** (compression vs elevated) relevant to **multi-day** horizons. |
| `ret_1d_rank`, `ret_10d_rank` | **Pct rank** of `ret_1d`, `ret_10d` **within date**. | **Cross-sectional** normalization so trees/linear models compare peers **on the same day**. |
| `rsi_14_rank`, `close_over_ma20_rank`, `volume_z_20d_rank`, `price_position_20d_rank` | Pct ranks of the named raw columns **within date**. | Same: **robust peer-relative** signals when **volatility levels** shift. |

Together with the original **`ret_5d_rank`, `ret_20d_rank`, `vol_20d_rank`**, ranks encourage **relative** bets in the CSI500 cross section.

*No fundamentals or alternative text data* appear in this module—only **OHLCV + CSI500 index levels**, consistent with the course bundle and easy leak checks.

### 1.2 Problem and prediction target

We solve a **cross-sectional regression** setup: at each decision date \(t\), each stock gets a feature vector built from information available at or before the **official close** on \(t\). The **label** is the **five trading-day forward total return** on the forward-adjusted close:

\[
y_{i,t} = \frac{\text{close}_{i,t+5}}{\text{close}_{i,t}} - 1
\]

In code this is `target_5d` with `FORWARD_HORIZON = 5`. We chose **five sessions** because it matches a **weekly economic horizon** typical for short-term CSI500 rotation and aligns with the course evaluation windows (multi-day holding periods). Models are trained to predict \(y\); portfolio construction uses predicted **level** (higher predicted forward return ⇒ higher score), not a binary label.

**Look-ahead:** Features use only lags, rolling windows ending at \(t\), and same-day OHLC that are known after the close (our training scripts align the training row to date \(t\) and shift the target with `close.shift(-5)`, so no future prices enter the feature block). Rows with missing features or target are dropped in `training_frame` / withheld at prediction in `prediction_frame`.

### 1.3 First draft — `features_1` vs `features_orig` (`features_orig`)

**`features_1.py`** was our **first authored draft**: it **keeps all 14** starter columns and adds **seven** short-horizon technicals — **`ret_2d`, `ret_3d`**, **`dist_from_ma5`, `dist_from_ma10`**, **`macd_10_20`** (fast EMA spread), **`vol_spike_ratio`** (volume vs **5d** mean), **`price_vol_sync`** (up day with rising volume). That step aimed at **faster-moving** signals for **narrow validation or live windows** and **intra-week** dynamics, still using essentially **close + volume** only (like the starter)—**no** `index.parquet`, **no** open/high/low block, **no** **excess vs CSI500**, **no** liquidity-impact ratios—so it stayed **easy to run** but **weak on the object we are graded on** (portfolio **excess** over the index).

### 1.4 Second draft — `feature_1_nicholai_extended` vs `features_1`

Submission 1 results are not promising so i explored other features. **`feature_1_nicholai_extended.py`** (it's named after a friend) **retains the entire `features_1` column set** and **requires full OHLCV** plus **`data/index.parquet`**. On top of **`features_1`**, it adds **intraday and range structure** — **`clv_1d`**, **`hl_range_pct`**, **`overnight_gap_1d`**, **Parkinson** variance from high/low; **trend / vol shape** — **`price_position_20d`**, **`bb_width_20d`**, **`macd_hist`**; **illiquidity** — **`amihud_1d`**, **`amihud_ma10`**; **benchmark-relative** **active returns** — **`ret_1d_ex_idx`**, **`ret_5d_ex_idx`**; **risk-adjusted momentum** — **`risk_adj_5d`**; and **six more cross-sectional ranks** (**`ret_1d`, `ret_10d`, `rsi_14`, `close_over_ma20`, `volume_z_20d`, `price_position_20d`**). Compared with **`features_1`**, extended is **longer to warm up** (more rolling windows, needs index alignment) but encodes **stock-specific vs market** variation and **bar-level** information that the starter and first draft could not see—closer to a **500-name excess** portfolio task.

In order to compare the performance with previous features, i trained the same models using **`feature_1_nicholai_extended.py`** and tuned the parameters (as of 20260430). Then i tested on the same winodw 0506 -0508 as submission 1. This version greater improved testing returns over the window of 0506-0508

### 1.5 Other experiments and why we froze `features_new`

We also tried **`feature_2.py`**, a **preset-based** alternative with **stronger 60d-style** shapes, **beta/corr** to the index, and optional feature bundles via **`FEATURE_PRESET`**: powerful for **regime** and **multi-week** structure, but **heavier** to tune and sometimes **misaligned** with a **single** fixed panel for **5d** targets unless presets are chosen carefully. 

Another problem is that even though **`feature_1_nicholai_extended`** performs well on 3-day rolling test windows and submission 1 window, it's failing behind when i did 5-day rolling tests. 

**Final choice.** **`features_new`** is **`feature_1_nicholai_extended`** plus **four** columns: **`ret_10d_ex_idx`**, **`ret_20d_ex_idx`** (medium-horizon **active return**, matching **weekly** momentum already in the panel), and **`dd_20d`**, **`vol_ratio_20_60`** (**local drawdown** and **short/long vol** regime). That kept **one import**, **43** features, good **excess-return** alignment, and **stability** in roll experiments—**leaner** than **`feature_2`**, **richer** than **`features_1`** alone.

### 1.6 Preprocessing and leakage discipline

- **Panel construction:** Per-stock time series are computed in `groupby("stock_code")` order; index fields are merged **on `date`** from `index.parquet`. In **`features_new`**, index excess features use the same **date-aligned** index close series as the extended module’s **1d/5d** index relatives.
- **Missing data:** Training uses `training_frame`, which **drops rows with NaN in any feature or target** (warm-up periods for rolling windows naturally missing early history).
- **Cross-sectional ranks:** Computed with `groupby("date")...rank(pct=True)` after the panel is stacked—**only peers on the same calendar date** are compared.
- **Scaling:** Tree models consume raw engineered values; **linear / MLP** baselines apply scalers inside their own pipelines (`baseline_ridge`, `baseline_mlp`), not inside this module.
- **Train / validation / test:** Enforced in experiment scripts by **cutting the calendar** (`max_date`, holdout blocks, roll-forward `as-of`). We do **not** shuffle random rows across dates.

We did **not** run automatic correlation-based feature pruning for this report draft: the full **`FEATURE_COLUMNS`** list is used as resolved by **`features_new`** (default groups) so results remain **reproducible** from a single **`--features-module features_new`** (or equivalent import in ensemble code).

### 1.7 Feature selection

**None beyond the default group union:** all **43** columns in **`features_new.FEATURE_COLUMNS`** (default **`FEATURES_NEW_GROUPS`**) are kept so the report, ensemble scripts, and Gradescope CSVs trace to **`features_new.py`**. Finer ablations (dropping **`long_relative`** or **`risk_shape`** only, env-based) can be documented in Analysis if you run them; dropping **`extended`** would remove the Nicholai stack entirely and is not the default.

---

## 2. Models  — *how I trained and built the portfolio*

Shared constants across most baselines: 
- **`VAL_DAYS = 10`**, **`EMBARGO_DAYS = 5`** trading days between the last training date and the first validation date (embargo ≥ **5d** forward label horizon so targets do not overlap validation feature dates). 
- **Scoring a trial**: **Rank IC** is always **mean cross-sectional Spearman** between predictions and realized **`target_5d`**, averaging over validation days (days with **< 20** names skipped).  **`--mean-ic-tie-tol`** (default **0.005**): any trial within this **gap below the best mean IC** is treated as a tie; among those, pick **lower sample std** (`ddof=1`) of **per-fold** ICs—prefers **stable** validation across windows.
- **`--cv-folds`** (default **8**): **non-overlapping** validation blocks stepped back along the calendar; each fold uses the same **10d val / 5d embargo** geometry. **Fold 0** is the **most recent** validation window.
- **Grid stages** — Each model's script turns those ideas into **explicit comma grids** (defaults below; override via CLI). Stages run **only when the corresponding `--tune-*` flag is passed**.

**All training / ensemble / roll / consensus Python entry points in this repo**:

- **XGBoost:** `baseline_xgboost.py`, `tune_bsl_xgboost.py`, `baseline_xgboost_top30.py`, `tune_bsl_xgboost_top30.py`
- **LightGBM:** `baseline_lightgbm.py`
- **MLP:** `baseline_mlp.py`
- **Linear (Ridge / ElasticNet / Huber):** `baseline_ridge.py`
- **Random Forest:** `baseline_randomforest.py`
- **Ensemble driver:** `baseline_ensemble_uniform.py`
- **Locked / preset ensemble wrappers:** `ensemble_uniform_locked.py`, `ensemble_uniform_locked_trees.py`,`ensemble_uniform_locked_extended_uniform_mlp.py`, `ensemble_uniform_locked_nic3d_xgb_tuned.py`, `ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py`, `ensemble_locked_xgb_lgb_features_new.py`, `ensemble_locked_xgb_lgb_nicholai_extended.py`, `ensemble_uniform_features_new_from_experiment_csvs.py`
- **Walk-forward roll drivers:** `run_xgb_roll_score.py`, `run_lgb_roll_score.py`, `run_mlp_roll_score.py`, `run_rf_roll_score.py`, `run_linear_roll_score.py`, `run_ensemble_uniform_locked_roll_score.py`, `run_ensemble_locked_xgb_lgb_roll_score.py`
- **Consensus (multi-CSV):** `build_consensus_top30_tiered.py`

### 2.1 XGBoost — `baseline_xgboost.py` and `tune_bsl_xgboost.py`


**Experiment log** : (abridged from `docs/xgboost-experiment-runs.csv`; every row is one logged run). Geometry **`val=10`**, embargo **`5`**, **`early_stopping_rounds=30`**, **`colsample_bytree=0.8`**, **`gamma=0`** unless the notes say otherwise. **`H`** = forward-return horizon (sessions). **`Date`** = prediction cut **`--as-of`** in **`YYYY-MM-DD`** (from CSV `as_of_YYYYMMDD`; **latest** / missing → **—**). **The last row is the chosen XGBoost recipe for `features_new`.**

| # | Date | Variant | H | `n_est` | `depth` | `lr` | `sub` | `mcw` | `reg_λ` | K | `as_of` |
| ---: | --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --- |
| 1 | — | default `features` | 5 | 400 | 5 | 0.05 | 0.8 | 10 | 1.0 | 50 | latest |
| 2 | 2026-04-21 | default `features` | 5 | 400 | 5 | 0.05 | 0.8 | 10 | 1.0 | 50 | 20260421 |
| 3 | 2026-04-21 | default `features` | 5 | 800 | 5 | 0.05 | 0.8 | 10 | 1.0 | 50 | 20260421 |
| 4 | 2026-04-21 | default `features` | 5 | 800 | 3 | 0.05 | 0.8 | 10 | 1.0 | 50 | 20260421 |
| 5 | 2026-04-21 | default `features` | 5 | 800 | 3 | 0.05 | 0.8 | 20 | 1.0 | 50 | 20260421 |
| 6 | 2026-04-21 | default `features` | 5 | 800 | 3 | 0.05 | 0.7 | 10 | 1.0 | 50 | 20260421 |
| 7 | 2026-04-21 | default `features` | 5 | 800 | 3 | 0.05 | 0.7 | 10 | 0.5 | 50 | 20260421 |
| 8 | 2026-04-30 | default `features` | 5 | 800 | 5 | 0.08 | 0.8 | 10 | 1.0 | 50 | 20260430 |
| 9 | — | default `features` | 5 | 800 | 4 | 0.08 | 0.8 | 10 | 1.0 | 50 | — (roll WF) |
| 10 | 2026-04-30 | `features_orig` | 5 | 800 | 4 | 0.08 | 0.7 | 10 | 1.0 | 50 | 20260430 |
| 11 | 2026-04-30 | `features_1_nicholai` | 5 | 800 | 4 | 0.08 | 0.6 | 20 | 1.0 | 50 | 20260430 |
| 12 | 2026-04-30 | `features_1_nic_3days` | 3 | 800 | 7 | 0.08 | 0.8 | 20 | 1.0 | 50 | 20260430 |
| 13 | 2026-04-30 | `features_1_nic_3days` | 3 | 800 | 7 | 0.08 | 0.8 | 20 | 1.0 | 30 | 20260430 |
| 14 | 2026-04-30 | `features_1_nic_3days` | 3 | 800 | 5 | 0.03 | 0.8 | 10 | 1.0 | 30 | 20260430 |
| 15 | 2026-04-30 | `feature_1_nicholai_extended` | 5 | 800 | 7 | 0.03 | 0.8 | 10 | 1.0 | 50 | 20260430 |
| 16 | 2026-04-30 | **`features_new`** | 5 | 800 | 5 | 0.08 | 0.6 | 10 | 1.0 | 50 | 20260430 |
| **17** | **2026-04-30** | **`features_new` (final)** | 5 | **800** | **7** | **0.08** | **0.8** | **10** | **1.0** | **50** | **20260430** |

I built a script for tuning. **`tune_bsl_xgboost.py`** adds:



  | Order | Flag | Argument | Default grid (comma-separated) |
  | :-: | --- | --- | --- |
  | 1 | `--tune-lr` | `--learning-rates` | `0.02, 0.03, 0.05, 0.08` (tree cap `--n-estimators-max` **800**, early stopping `--early-stopping-rounds` **30**) |
  | 2 | `--tune-max-depth` | `--max-depths` | `3, 4, 5, 6, 7` |
  | 3 | `--tune-min-child-weight` | `--min-child-weights` | `1, 5, 10, 15, 20, 30` |
  | 4 | `--tune-subsample` | `--subsamples` | `0.6, 0.7, 0.8, 0.9, 1.0` |
  | 5 | `--tune-colsample-bytree` | `--colsample-bytree-values` | `0.6, 0.7, 0.8, 0.9, 1.0` |
  | 6 | `--tune-reg-lambda` | `--reg-lambdas` | `0.5, 1, 2, 5` |
  | 7 | `--tune-gamma` | `--gammas` | `0, 0.05, 0.1, 0.2` |

- **Final submission model (XGBoost, from last CSV row):** train **`tune_bsl_xgboost.py`** with **`--features-module features_new`**, **`--as-of 20260430`**, **`--top-k 50`**, tree cap **`--n-estimators-max 800`** (same as **`n_estimators`** in the table after early stopping). Use **`learning_rate=0.08`**, **`max_depth=7`**, **`min_child_weight=10`**, **`subsample=0.8`**, **`colsample_bytree=0.8`**, **`reg_lambda=1`**, **`gamma=0`**, **`early_stopping_rounds=30`**. That run **selected `subsample=0.8`** on the grid (mean CV rank IC **`0.0224`**, std **`0.0296`**, **`tie_tol=0.005`**); holdout validation rank IC **`0.0253`**; example artifact **`submissions/xgboost_new.csv`** per log.



**Tuning-only excerpt — fold placement and ``mean IC → tie-break`` rule:**

```154:200:tune_bsl_xgboost.py
def _ts_cv_fold_bounds(
    n_dates: int,
    fold_index: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[int, int, int]:
    """Return (val_start_idx, val_end_idx, train_end_idx_exclusive) into sorted `all_dates`.

    `fold_index` 0 is the most recent validation window (at the end of the series).
    Training uses all_dates[:train_end_idx_exclusive]. Validation uses
    all_dates[val_start_idx:val_end_idx]. Indices between train_end and val_start are
    the embargo gap (discarded).
    """
    # val_i: [n - (i+1)*L - i*E, n - i*L - i*E)  for i = fold_index
    start_i = n_dates - (fold_index + 1) * val_days - fold_index * embargo_days
    end_i = n_dates - fold_index * val_days - fold_index * embargo_days
    train_end_excl = start_i - embargo_days
    return start_i, end_i, train_end_excl


def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One CV fold: train / embargo / val, same geometry as the single baseline split."""
    n = len(all_dates)
    start_i, end_i, train_end_excl = _ts_cv_fold_bounds(
        n, fold_index, val_days=VAL_DAYS, embargo_days=EMBARGO_DAYS
    )
    if start_i < 0 or train_end_excl < MIN_TRAIN_DATES:
        raise RuntimeError(
            f"CV fold {fold_index}: not enough history (n_dates={n}, "
            f"need >= {_min_dates_for_ts_cv(n_folds)})"
        )
    train_dates = all_dates[:train_end_excl]
    val_dates = all_dates[start_i:end_i]
    train_df = train_pool[train_pool["date"].isin(train_dates)]
    val_df = train_pool[train_pool["date"].isin(val_dates)]
    return train_df, val_df
```

```104:118:tune_bsl_xgboost.py
def _select_best_mean_then_lower_std(
    stats: Mapping[Any, tuple[float, float]],
    *,
    mean_ic_close_tol: float,
) -> tuple[Any, float, float]:
    """Maximize mean CV rank IC; among trials within `mean_ic_close_tol` of the best mean, pick lowest std."""
    items = [(k, m, s) for k, (m, s) in stats.items()]
    best_mean = max(m for _, m, _ in items)
    close = [(k, m, s) for k, m, s in items if m >= best_mean - mean_ic_close_tol]
    close.sort(key=lambda t: (t[2], -t[1]))
    k, m, s = close[0]
    return k, m, s
```


I wanted to see if choosing top 30 over 50 can improve our returns. So top-30 variants (**`baseline_xgboost_top30.py`**, **`tune_bsl_xgboost_top30.py`**) follow the same ideas with **`top_k`** / portfolio rules adjusted for that experiment.

### 2.2 LightGBM — `baseline_lightgbm.py`

Same **embargoed tail split** and **`rank_ic`** as XGBoost. **Default `features_1`** import in this repo’s script. Adds **`--cv-folds`** (**8** by default) to print **mean ± std** fold IC, optional **Cartesian grid** over comma-separated flags, and curated **`--depth-leaves-grid`** `(max_depth, num_leaves)` pairs. Training uses **`LGBMRegressor`** + **`lgb.early_stopping`** callback when available.

**Experiment log** (from `docs/lgb-experiment-runs.csv`; one row per logged run). **`mcs`** = `min_child_samples`; **`ES`** = `early_stopping_rounds`. **`Date`** = row **`date_iso`** from the CSV (log date). Rows **5–6** are **walk-forward** jobs (`run_lgb_roll_score.py`, **`cv_folds=0`** inside each window); **ES** not applicable (**—**). **The last row is the best `features_new` grid trial in this file** (highest logged validation rank IC for that module—details in the **Final submission model** bullet below).

| # | Date | Entry | Features | CV | `n_est` | `depth` | `leaves` | `lr` | `mcs` | ES |
| ---: | --- | --- | --- | :-: | :-: | :---: | :---: | :---: | :---: | :-: |
| 1 | 2026-05-06 | `baseline_lightgbm.py` | `features_1` | 8 | 400 | 7 | 63 | 0.03 | 20 | 30 |
| 2 | 2026-05-08 | `baseline_lightgbm.py` | `features_1` | 8 | 300 | 5 | 31 | 0.05 | 40 | 30 |
| 3 | 2026-05-10 | `baseline_lightgbm.py` | `feature_1_nicholai_extended` | 8 | 800 | 5 | 31 | 0.05 | 50 | 40 |
| 4 | 2026-05-10 | `baseline_lightgbm.py` | `features_new` | 8 | 300 | 5 | 31 | 0.05 | 40 | 30 |
| 5 | 2026-05-10 | `run_lgb_roll_score.py` | `features_new` | 0 | 300 | 5 | 31 | 0.05 | 40 | — |
| 6 | 2026-05-11 | `run_lgb_roll_score.py` | `feature_1_nicholai_extended` | 0 | 400 | 5 | 31 | 0.05 | 20 | — |
| 7 | 2026-05-08 | `baseline_lightgbm.py` | **`features_new` (final)** | 8 | **300** | **5** | **31** | **0.03** | **20** | **30** |

**Tuning grid** (one **Cartesian** slice for `baseline_lightgbm.py`; wider ranges in **`docs/2026-05-06_153045_lightgbm-tuning.md`**):

| Flag | Values |
| --- | --- |
| `--n-estimators` | 300, 400, 600, 800 |
| `--max-depth` | 5, 6, 7 |
| `--num-leaves` | 31, 61 |
| `--learning-rate` | 0.03, 0.05 |
| `--min-child-samples` | 20, 40, 50, 100 |
| `--min-split-gain` | 0 |
| `--early-stopping-rounds` | 30, 40 |
| `--random-state` | 42 |

- **Final submission model (LightGBM, last CSV row):** **`baseline_lightgbm.py`** with **`--features-module features_new`**, **`--cv-folds 8`**, **`--as-of 20260508`**, **`--top-k 50`**, grid winner **`n_estimators=300`**, **`max_depth=5`**, **`num_leaves=31`**, **`learning_rate=0.03`**, **`min_child_samples=20`**, **`min_split_gain=0`**, **`early_stopping_rounds=30`**. Other flags at script defaults: **`boosting_type=gbdt`**, **`subsample=0.8`**, **`subsample_freq=1`**, **`colsample_bytree=0.8`**, **`reg_lambda=1`**, **`reg_alpha=0`**. Reported **validation rank IC `0.1069`**, early stopping **best iteration 15**, **`valid_0` L2 `0.00448928`**, output **`submissions/lgb_new.csv`**.

```173:223:baseline_lightgbm.py
def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    boosting_type: str,
    n_estimators: int,
    max_depth: int,
    num_leaves: int,
    learning_rate: float,
    subsample: float,
    subsample_freq: int,
    colsample_bytree: float,
    min_child_samples: int,
    min_split_gain: float,
    reg_lambda: float,
    reg_alpha: float,
    max_bin: int | None,
    early_stopping_rounds: int,
    random_state: int | None,
) -> lgb.LGBMRegressor:
    params: dict = {
        "boosting_type": boosting_type,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "subsample_freq": subsample_freq,
        "colsample_bytree": colsample_bytree,
        "min_child_samples": min_child_samples,
        "min_split_gain": min_split_gain,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
        "objective": "regression",
    }
    if max_depth >= 0:
        params["max_depth"] = max_depth
    params["num_leaves"] = num_leaves
    if max_bin is not None:
        params["max_bin"] = max_bin

    model = lgb.LGBMRegressor(**params)
    _fit_lgbm(
        model,
        train_df[FEATURE_COLUMNS],
        train_df[TARGET_COLUMN],
        [(val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN])],
        early_stopping_rounds=early_stopping_rounds,
    )
    return model
```

### 2.3 MLP — `baseline_mlp.py`

**`sklearn`** **`Pipeline(RobustScaler|StandardScaler, MLPRegressor)`**, Adam + ReLU. Unlike §2.1 XGBoost we did **not** run a large staged grid search: practice followed **`docs/2026-04-27_200831_mlp-run-and-tuning.md`**—mostly the script’s **default five-point** **`alpha`** sweep on a **fixed validation** window, **manual** changes to **`hidden` / `learning_rate_init` / `max_iter`**, and for late candidates **`--hparam-cv-folds 8`** over **small** Cartesian grids (**mean rank IC**, ties → **lower std**). Optional **`--max-train-days`** with **`--refit-full`**. Default feature module **`features_1`**.

**Experiment log** (from `docs/mlp-experiment-runs.csv`; one row per CSV record). **`Date`** = calendar from **`as_of_YYYYMMDD`** when eight digits (**`YYYY-MM-DD`**); roll / aggregate rows use the date in **`model`** or **—**. **`Entry`** = **`baseline_mlp.py`**, **`run_mlp_roll_score.py`**, or **`(summary)`**. **`CV`** = TS-CV folds (**`8`**, **`0`** = walk-forward only, **—** = n/a). **`α*`** = chosen L2. **`H`** = `forward_horizon`. Blank CSV numerics → **—**; full training rows often **`batch_size=16384`**. **Last row = final `feature_1_nicholai_extended` run.**

| # | Date | Entry | Features | CV | `hidden` | `lr_init` | `max_iter` | `α*` | H | K | `as_of` |
| ---: | --- | --- | --- | :-: | --- | :-: | :-: | --- | :-: | :-: | --- |
| 1 | — | `baseline_mlp.py` | `features` | — | 128,64 | 0.001 | 200 | — | 5 | 50 | latest |
| 2 | 2026-04-21 | `baseline_mlp.py` | `features` | — | 128,64 | 0.001 | 200 | 1e-5 | 5 | 50 | 20260421 |
| 3 | 2026-04-21 | `baseline_mlp.py` | `features` | — | 64 | 0.001 | 200 | 1e-5 | 5 | 50 | 20260421 |
| 4 | 2026-04-21 | `baseline_mlp.py` | `features_2`† | — | 256,128 | 0.001 | 200 | 3e-4 | 5 | 50 | 20260421 |
| 5 | 2026-04-01 | `run_mlp_roll_score.py` | `features_1` | 0 | 128,64 | — | — | — | — | — | 20260401 |
| 6 | 2026-04-08 | `run_mlp_roll_score.py` | `features_1` | 0 | 128,64 | — | — | 3e-5 | — | — | 20260408 |
| 7 | 2026-04-15 | `run_mlp_roll_score.py` | `features_1` | 0 | 128,64 | — | — | 1e-4 | — | — | 20260415 |
| 8 | 2026-04-22 | `run_mlp_roll_score.py` | `features_1` | 0 | 128,64 | — | — | 1e-3 | — | — | 20260422 |
| 9 | — | `run_mlp_roll_score.py` | `features_orig` | 0 | 128,64 | — | — | — | — | — | — |
| 10 | — | `run_mlp_roll_score.py` | `features_orig` | 0 | — | — | — | — | — | — | — |
| 11 | — | `run_mlp_roll_score.py` | `features_orig` | 0 | — | — | — | — | — | — | — |
| 12 | — | `run_mlp_roll_score.py` | `features_orig` | 0 | — | — | — | — | — | — | — |
| 13 | 2026-04-30 | `baseline_mlp.py` | `features_orig` | — | — | 0.001 | 100 | 0.001 | — | — | 20260430 |
| 14 | 2026-04-01 | `baseline_mlp.py` | `features_2` | — | 128,64 | 0.001 | 200 | 1e-4 | — | — | 20260401 |
| 15 | — | `run_mlp_roll_score.py` | `features_2` | 0 | — | — | — | 3e-5 | — | — | — |
| 16 | — | `run_mlp_roll_score.py` | `features_2` | 0 | — | — | — | 1e-3 | — | — | — |
| 17 | — | `run_mlp_roll_score.py` | `features_2` | 0 | — | — | — | 3e-4 | — | — | — |
| 18 | 2026-04-30 | `baseline_mlp.py` | `features_2` | — | 128,64 | 0.001 | — | 1e-4 | — | — | 20260430 |
| 19 | 2026-04-30 | `baseline_mlp.py` | `features_1` | — | 64 | 0.003 | 100 | 0.001 | — | — | 20260430 |
| 20 | 2026-04-30 | `baseline_mlp.py` | `features_1` | **8** | 128,64 | 0.003 | 100 | 3e-4 | — | — | 20260430 |
| 21 | — | `(summary)` | `features_1` | — | — | — | — | — | — | — | — |
| 22 | 2026-05-04 | `run_mlp_roll_score.py` | `features_1` | 0 | 128,64 | 0.003 | 100 | 3e-4 | 5 | 50 | 20251010-20260428 |
| 23 | 2026-04-30 | `baseline_mlp.py` | `features_1_nicholai` | **8** | 128,64 | 0.003 | 100 | 3e-4 | 5 | 50 | 20260430 |
| **24** | **2026-04-30** | **`baseline_mlp.py`** | **`feature_1_nicholai_extended` (final)** | **8** | **64** | **0.001** | **100** | **3e-4** | **5** | **50** | **20260430** |

†CSV **`model`** = `feature-engineered-mlp`; mapped here to **`features_2`**.

**Hyperparameter grids (from `docs/mlp-experiment-runs.csv`, aligned with `docs/2026-04-27_200831_mlp-run-and-tuning.md`).** Blank **`alphas`** in the CSV ⇒ script **default** sweep. No multi-phase tree-style search—only the combinations below were used across runs.

| Parameter | Values / grid | How it was set |
| --- | --- | --- |
| **`alpha`** | **`1e-5, 3e-5, 1e-4, 3e-4, 1e-3`** (default **5** points) | **5** points when CSV **`alphas`** blank; **one** value when logged (e.g. roll windows, or **`3e-4`** only for **`features_1_nicholai`**) |
| **`hidden` / `hidden_layer_sizes`** | **`(128,64)`**, **`(64)`**, **`(256,128)`** | Compared **across runs** (April **21**: three widths × five **`alpha`** for `features_2`; other rows one width at a time) |
| **`learning_rate_init`** | **`0.001`**, **`0.003`** | Fixed per experiment (hand-chosen) |
| **`max_iter`** | **`100`**, **`200`** | Same |
| **`batch_size`** | **`16384`** | Default when logged |
| **`scaler`** | **`standard`** (primary) | Doc allows **`robust`**; CSV rows use **standard** |
| **`max_train_days`** | **`504`** where specified | Tuning-doc default (~2y sessions) |
| **`hparam_cv_folds`** | **`0`** / implicit (single val + roll) vs **`8`** | **`8`** only for late **`baseline_mlp.py`** CV rows (e.g. **`features_1`** / **`feature_1_nicholai_extended`**) |

- **Final MLP (CSV row 24):** **`baseline_mlp.py`** with **`--features-module feature_1_nicholai_extended`**, **`hidden=(64,)`**, **`learning_rate_init=0.001`**, **`max_iter=100`**, **`alpha=3e-4`**, **`batch_size=16384`**, **`scaler=standard`**, **`max_train_days=504`**, **`hparam_cv_folds=8`**, **`as_of 20260430`**, **`top_k=50`**, **`submissions/mlp_extended.csv`**.

```304:337:baseline_mlp.py
def _make_pipeline(
    hidden_layer_sizes: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    random_state: int,
    early_stopping: bool,
    tol: float,
    batch_size: int | str,
    scaler: ScalerName,
    verbose: bool,
) -> Pipeline:
    if scaler == "robust":
        pre = RobustScaler(with_centering=True, with_scaling=True, quantile_range=(5.0, 95.0))
    else:
        pre = StandardScaler()
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate="adaptive",
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        shuffle=True,
        random_state=random_state,
        tol=tol,
        early_stopping=early_stopping,
        validation_fraction=0.1 if early_stopping else 0.0,
        n_iter_no_change=20,
        verbose=verbose,
    )
    return Pipeline([("scaler", pre), ("mlp", mlp)])
```

### 2.4 Ridge / ElasticNet / Huber — `baseline_ridge.py`

**`Pipeline(scaler, linear)`** with optional **`recency_sample_weights`** (exponential half-life on training rows). **`--cv-folds 8`** (default): each **(α, ℓ₁ ratio, …)** grid point gets **mean fold rank IC**; ties break on **lower std** (`_is_better_cv_score`). Winning config **refits on full `train_pool`** before prediction. Default **`features_1`**, default **`top_k = 30`** (fully invested in **30** names—still respects min **30** rule).

**Experiment log** (from **`docs/linear-experiment-runs.csv`**; one row per logged run). **`Date`** = **`date_iso`**. **`CV`** = time-series CV folds. **`ε`** / **`recency`** omitted (blank in CSV). Rows sorted as in the CSV.

| # | Date | Entry | Features | CV | est | scaler | α | ℓ₁ | mean IC | std IC | submission |
| ---: | --- | --- | --- | :-: | --- | --- | :---: | :---: | :---: | :---: | --- |
| 1 | 2026-05-08 | `baseline_ridge.py` | `features_1` | 8 | elasticnet | robust | 0.01 | 0.5 | 0.0536 | 0.0648 | — |
| 2 | 2026-05-09 | `baseline_ridge.py` | — | 8 | elasticnet | robust | 0.01 | 0.3 | 0.0038 | 0.0453 | `submissions/ridge_enet_sweep.csv` |
| 3 | 2026-05-09 | `baseline_ridge.py` | `feature_1_nicholai_extended` | 8 | elasticnet | robust | 0.001 | 0.5 | 0.0139 | 0.0977 | `submission_ridge.csv` |
| 4 | 2026-05-10 | `baseline_ridge.py` | **`features_new`** | 8 | elasticnet | robust | 0.001 | **0.2** | **0.0087** | **0.0778** | **`submissions/linear_new.csv`** |
| 5 | 2026-05-08 | `baseline_ridge.py` | `features_new` | 8 | elasticnet | robust | 0.001 | 0.8 | −0.0086 | 0.1151 | `submissions/linear_new.csv` |

**Parameter tuning** (from **`docs/2026-05-08_143000_baseline-ridge-tuning.md`**; selection inside **`baseline_ridge.py`** by **mean validation rank IC**, ties → **lower std** of daily ICs over the val window):

| Flag | Role | Suggested exploration |
| --- | --- | --- |
| `--alphas` | Regularization strength | Default Ridge grid is broad (`1e-3`…`1e4`, 16 log-spaced points). Manual grids: **log-spaced** (~1.5×–3×); **refine** around the IC peak. |
| `--scaler` | Feature scaling | **`standard`** vs **`robust`**; **robust** helps heavy-tailed panel features. |
| `--recency-half-life` | Training row weights (`>0`) | Try **off (0)** first; then **`30`, `60`, `120`** trading-day half-life if nonstationarity matters. |
| `--val-days` | Validation length | Default **10** (matches tree baselines); **15–20** can stabilize IC at some train-length cost. |
| `--embargo-days` | Train/val gap | Default **5**; change only for alignment with another design. |
| `--estimator` | Model family | Default **`ridge`**. **`elasticnet`** adds **`--l1-ratios`** (comma list; Cartesian with **`--alphas`**). **`huber`** adds **`--huber-epsilon`** (comma list); if **`--alphas`** omitted, defaults to **`logspace(-4, 0, 9)`**. |

- **Note:** Row **4** is the logged **`features_new`** ElasticNet winner (**`l1_ratio=0.2`**); row **5** is the same module with **`l1_ratio=0.8`**. Row **3** uses **`feature_1_nicholai_extended`**. Fold-by-fold IC and offline/live scoring live in the CSV **`notes`** column.

```233:253:baseline_ridge.py
def _fit_linear_pipe(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    estimator: str,
    scaler_name: str,
    alpha: float,
    l1_ratio: float | None,
    epsilon: float | None,
    recency_half_life: float | None,
) -> Pipeline:
    model = _make_sklearn_model(estimator, alpha=alpha, l1_ratio=l1_ratio, epsilon=epsilon)
    pipe = Pipeline([("scaler", _make_scaler(scaler_name)), ("linear", model)])
    X_tr = train_df[feature_columns]
    y_tr = train_df[target_column]
    fit_kw: dict[str, Any] = {}
    if recency_half_life is not None and recency_half_life > 0:
        fit_kw["linear__sample_weight"] = recency_sample_weights(train_df["date"], recency_half_life)
    pipe.fit(X_tr, y_tr, **fit_kw)
    return pipe
```

### 2.5 Random Forest — `baseline_randomforest.py`

**`RandomForestRegressor`**; default **wide** comma grids for **`n_estimators`**, **`max_depth`**, **`min_samples_leaf`**. **`--cv-folds 8`**: **Cartesian grid** scored by **mean fold IC**, tie-break **lower std**; **`--cv-folds 0`**: single holdout. Refit winner on full **`train_pool`**.

**Experiment log** (from **`docs/random-forest-experiment-runs.csv`**; columns through **`as_of_YYYYMMDD`** only). **`CV`** = TS-CV folds (**`8`**) or **`0`** (roll / no inner CV). **`max_depth`** **`none`** = unrestricted (`None`). Blank CSV fields → **—**.

| # | `date_iso` | `script` | `features_module` | `cv_folds` | `n_estimators` | `max_depth` | `min_samples_leaf` | `min_samples_split` | `max_features` | `criterion` | `bootstrap` | `random_state` | `cv_mean_ic` | `cv_std_ic` | `as_of_YYYYMMDD` |
| ---: | --- | --- | --- | :-: | :-: | --- | :-: | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-05-09 | `baseline_randomforest.py` | `feature_1_nicholai_extended` | 8 | 600 | 12 | 20 | — | — | — | — | — | 0.0244 | 0.0873 | 20260430 |
| 2 | — | `baseline_randomforest.py` | `features_new` | 8 | 400 | none | 12 | — | — | — | — | — | — | — | — |
| 3 | 2026-05-10 | `run_rf_roll_score.py` | `feature_1_nicholai_extended` | 0 | 600 | 12 | 20 | — | — | — | — | — | — | — | — |
| 4 | 2026-05-08 | `baseline_randomforest.py` | `features_new` | 8 | 400 | 20 | 20 | — | — | — | — | — | 0.0062 | 0.0515 | 20260430 |

**Tuning grid** (**Cartesian product** of comma-separated axes; **`docs/2026-05-09_200000_baseline-random-forest.md`**). Every combination is one **trial**; each trial is scored by **mean CV rank IC** with tie-break **lower** std across folds.

| Flag | Meaning | Default | `#` in product |
| --- | --- | --- | :-: |
| `--n-estimators` | Number of trees (more → lower ensemble variance, slower). | 300, 450, 600, 800, 1000 | 5 |
| `--max-depth` | Max tree depth; **`none`** (or **`-1`** in the parser) → **unlimited** depth in sklearn. | 8, 12, 16, 24, none | 5 |
| `--min-samples-leaf` | Minimum training samples in a leaf; larger → shallower / smoother trees. | 8, 20, 50, 120 | 4 |
| `--max-features` | Features eligible per split (`sqrt`, `log2`, or numeric). | `sqrt` | — |
| `--max-samples` | Row subsample fraction per tree when bootstrap is on. | `0.8` | — |
| `--min-samples-split` | Min samples to split an internal node. | `2` | — |
| `--random-state` | Reproducibility seed for the forest. | unset | — |

**`#` in product** counts default values on each **Cartesian axis** when that flag is omitted; **—** = single setting, not multiplied in the **n_est × depth × leaf** grid. **Total default trials:** **5 × 5 × 4 = 100** (slow at full default; shorten comma lists while iterating).

**Small grid, 8-fold CV**: 
python baseline_randomforest.py --features-module features_orig --n-estimators 400,600 --max-depth 12,20,none --min-samples-leaf 20,40



```104:134:baseline_randomforest.py
def rank_ic(y_true: np.ndarray, y_pred: np.ndarray, dates: np.ndarray) -> float:
    ics: list[float] = []
    for d in np.unique(dates):
        mask = dates == d
        if mask.sum() < 20:
            continue
        rho, _ = spearmanr(y_true[mask], y_pred[mask])
        if not np.isnan(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else float("nan")


def _cv_fold_ic_std(ics: Sequence[float]) -> float:
    arr = np.asarray([x for x in ics if not np.isnan(x)], dtype=float)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _is_better_cv(mean_new: float, std_new: float, mean_best: float, std_best: float) -> bool:
    if np.isnan(mean_new):
        return False
    if mean_new > mean_best + 1e-12:
        return True
    if mean_new < mean_best - 1e-12:
        return False
    if np.isnan(std_new):
        return False
    if np.isnan(std_best):
        return True
    return std_new + 1e-12 < std_best
```

```154:176:baseline_randomforest.py
def time_series_cv_split(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    fold_index: int,
    n_folds: int,
    *,
    val_days: int,
    embargo_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(all_dates)
    start_i, end_i, train_end_excl = _ts_cv_fold_bounds(
        n, fold_index, val_days=val_days, embargo_days=embargo_days
    )
    if start_i < 0 or train_end_excl < MIN_TRAIN_DATES:
        raise RuntimeError(
            f"CV fold {fold_index}: not enough history (n_dates={n}, "
            f"need >= {_min_dates_for_ts_cv(n_folds, val_days, embargo_days)})"
        )
    train_dates = all_dates[:train_end_excl]
    val_dates = all_dates[start_i:end_i]
    train_df = train_pool[train_pool["date"].isin(train_dates)]
    val_df = train_pool[train_pool["date"].isin(val_dates)]
    return train_df, val_df
```

```235:309:baseline_randomforest.py
def _make_rf(
    *,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    min_samples_split: int,
    max_features,
    max_samples: float | None,
    bootstrap: bool,
    n_jobs: int,
    random_state: int | None,
) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        max_samples=max_samples,
        bootstrap=bootstrap,
        n_jobs=n_jobs,
        random_state=random_state,
    )


def run_rf_cv(
    train_pool: pd.DataFrame,
    all_dates: np.ndarray,
    *,
    n_folds: int,
    val_days: int,
    embargo_days: int,
    feature_cols: list[str],
    target_col: str,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    min_samples_split: int,
    max_features,
    max_samples: float | None,
    bootstrap: bool,
    n_jobs: int,
    random_state: int | None,
    verbose_folds: bool,
) -> list[float]:
    need = _min_dates_for_ts_cv(n_folds, val_days, embargo_days)
    if len(all_dates) < need:
        raise RuntimeError(
            f"Time-series CV needs at least {need} trading days in train_pool for "
            f"{n_folds} folds (got {len(all_dates)}). Use --cv-folds 0 or fewer folds."
        )
    fold_ics: list[float] = []
    for i in range(n_folds):
        tr, va = time_series_cv_split(
            train_pool, all_dates, i, n_folds, val_days=val_days, embargo_days=embargo_days
        )
        rf = _make_rf(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features,
            max_samples=max_samples,
            bootstrap=bootstrap,
            n_jobs=n_jobs,
            random_state=random_state,
        )
        rf.fit(tr[feature_cols], tr[target_col])
        pred = rf.predict(va[feature_cols])
        ic = rank_ic(va[target_col].to_numpy(), pred, va["date"].to_numpy())
        fold_ics.append(ic)
        if verbose_folds:
            v0, v1 = va["date"].min().date(), va["date"].max().date()
            print(f"      CV fold {i + 1}/{n_folds} (val {v0} .. {v1}): rank IC = {ic:.4f}", flush=True)
    return fold_ics
```

```395:411:baseline_randomforest.py
    n_est_raw = args.n_estimators if args.n_estimators else DEFAULT_N_ESTIMATORS_GRID
    depth_raw = args.max_depth if args.max_depth else DEFAULT_MAX_DEPTH_GRID
    leaf_raw = args.min_samples_leaf if args.min_samples_leaf else DEFAULT_MIN_SAMPLES_LEAF_GRID

    n_est_l = [int(x.strip()) for x in str(n_est_raw).split(",") if x.strip()]
    depth_l = _parse_int_or_none_list(depth_raw, default=None)
    leaf_l = [int(x.strip()) for x in str(leaf_raw).split(",") if x.strip()]
    if not n_est_l or not depth_l or not leaf_l:
        p.error("Grid parse produced empty list; check comma-separated flags.")

    max_feat = _parse_max_features(args.max_features)
    bootstrap = not args.no_bootstrap
    max_samples = float(args.max_samples) if bootstrap else None
    if bootstrap and max_samples is not None and max_samples > 1.0 + 1e-9:
        p.error("--max-samples must be <= 1.0 when bootstrap=True")

    grid = list(itertools.product(n_est_l, depth_l, leaf_l))
```

```489:531:baseline_randomforest.py
        for j, (n_est, mdepth, mleaf) in enumerate(grid):
            print(
                f"\n   Trial {j + 1}/{len(grid)}: n_estimators={n_est} max_depth={mdepth} "
                f"min_samples_leaf={mleaf}",
                flush=True,
            )
            if cv_folds >= 2:
                fold_ics = run_rf_cv(
                    train_pool,
                    all_dates,
                    n_folds=cv_folds,
                    val_days=val_days,
                    embargo_days=embargo_days,
                    feature_cols=FEATURE_COLUMNS,
                    target_col=TARGET_COLUMN,
                    n_estimators=n_est,
                    max_depth=mdepth,
                    min_samples_leaf=mleaf,
                    min_samples_split=int(args.min_samples_split),
                    max_features=max_feat,
                    max_samples=max_samples,
                    bootstrap=bootstrap,
                    n_jobs=int(args.n_jobs),
                    random_state=args.random_state,
                    verbose_folds=bool(args.verbose_folds),
                )
                arr = np.asarray(fold_ics, dtype=float)
                valid = arr[~np.isnan(arr)]
                if valid.size == 0:
                    cv_mean, cv_std = float("nan"), float("nan")
                else:
                    cv_mean = float(np.mean(valid))
                    cv_std = _cv_fold_ic_std(list(valid))
                print(f"      CV mean IC = {cv_mean:.4f}  |  CV std (across folds) = {cv_std:.4f}", flush=True)
                if best_params is None or _is_better_cv(cv_mean, cv_std, best_mean, best_std):
                    best_mean = cv_mean
                    best_std = cv_std
                    best_params = {
                        "n_estimators": n_est,
                        "max_depth": mdepth,
                        "min_samples_leaf": mleaf,
                    }
                    best_fold_ics = list(fold_ics)
```

**Refit** (not shown): best **`(n_estimators, max_depth, min_samples_leaf)`** retrains on **full** **`train_pool`**, then **`prediction_frame`** → **scores** → **`build_portfolio`** (rank weights + **10%** cap loop, same as other baselines).

### 2.6 Ensemble — `baseline_ensemble_uniform.py` (and locked `ensemble_locked_*.py`)

Design background: **`docs/2026-05-08_151530_ensemble-methods.md`** (uniform z-scored average ≈ **Method 1**, rank-percentile blend ≈ **Method 5**, simplex objectives ≈ **Method 3** convex blend). Blend **weights** (except **`uniform`** / **`uniform_rank_pct`**) are chosen on the **same** embargoed **validation** predictions as the diagnostics—avoid using test-period returns to tune **`w`** (see doc pitfalls / **`MEMORY.md`**).

**Per-member training.** Each member (**`xgb`**, **`lgb`**, **`mlp`**, **`lin`**, **`rf`**) can use its own **`--*-features-module`** (default stack often **`features_1_nicholai`**). Geometry matches the tree baselines: **`VAL_DAYS`** = **10**, **`EMBARGO_DAYS`** = **5**. Trees use their validation row for early stopping; **`rf`** fits **train rows only**; **`mlp`** calls **`fit_mlp_final`** (single architecture by default). Validation outputs are merged with **`_merge_val_predictions`**: **inner join** on **`(date, stock_code)`** so **`P_val`** and **`y`** share one complete panel.

**Blending (`--blend-method`).**

- **`uniform`** — On **each date** in the holdout, every column of **`P_val`** is **cross-sectionally z-scored**; the trial score is the **equal-weight mean** of those z-scores (same recipe at **`as-of`**: z-score each member’s prediction vector, then average). Reported **holdout rank IC** uses the same construction (**`_blended_val_rank_ic`**).

- **`uniform_rank_pct`** — Per date, each member’s scores → **linear rank percentiles** in **[0, 1]** (best name → **1**); blend = **mean** across members. Robust when tree vs MLP **scales** disagree (**doc Method 5** flavor).

- **`perf_softmax_ic`** — Nonnegative **`w`** with **`Σw = 1`** from **`softmax(signal / τ)`** on each member’s **holdout rank IC** (or **`--member-metric-values`** overrides, e.g. walk-forward ICs). **`τ`** = **`--ic-weight-temperature`** (smaller → sharper concentration on the best signal). Validation and inference blends = **`P w`** on **raw** scores. **Only** **`--cv-folds 0`** or **`1`**.

- **`simplex_mse`** — **`scipy.optimize.minimize`** (**SLSQP**): minimize **mean** **`(P_val w − y)²`**, **`w ≥ 0`**, **`Σw = 1`**. Inference: **`X_pred w`** on **raw** as-of scores (levels consistent with MSE).

- **`simplex_ic`** — Same simplex, maximize **mean rank IC** of **`Z w`** where **`Z`** is **`P_val`** **z-scored per date**. **Multi-start** (uniform, near-vertex, **Dirichlet** draws) reduces bad local optima. Inference: **`Zp @ w`** with **`Zp`** = cross-sectional z-score of the **single** prediction cross-section.

With **`--cv-folds ≥ 2`**, the script additionally walks **rolling** validation blocks on **`train_pool`** and prints per-fold ICs for each member and the z-mean blend; the **submission** path still refits members on the **final** holdout split and applies the blend rule below.

**Portfolio.** As-of predictions are **concatenated** per member; **`dropna(how="any")`** enforces a **common** universe (≥ **30** names). **`build_portfolio`** takes the blended **score** **`Series`**, sorts **descending**, keeps top **`--top-k`** (**50** default), turns ranks into **positive** weights via **`--portfolio-weight-scheme`**: **`linear`** (`K, K−1, …, 1`), **`rank_squared`**, or **`rank_exp`** with **`--portfolio-exp-temperature`**. Then the **iterative 10% cap** reallocates excess to uncapped names until constraints match **long-only** rules (≥ **30** names, **weights sum 1** within tolerance).

```1227:1253:baseline_ensemble_uniform.py
    X_pred = score_df[models].to_numpy(dtype=float)

    if args.blend_method == "uniform":
        z_parts = [_cross_sectional_z(score_df[c]) for c in models]
        blend = pd.concat(z_parts, axis=1).mean(axis=1)
    elif args.blend_method == "uniform_rank_pct":
        r_parts = [_pct_rank_higher_best(score_df[c]) for c in models]
        blend = pd.concat(r_parts, axis=1).mean(axis=1)
    elif args.blend_method == "perf_softmax_ic":
        assert perf_softmax_w is not None
        blend = pd.Series(score_df.loc[:, models].to_numpy(dtype=float) @ perf_softmax_w, index=score_df.index, name="blend")
    elif args.blend_method == "simplex_mse":
        assert simplex_w is not None
        blend = pd.Series(X_pred @ simplex_w, index=score_df.index, name="blend")
    else:
        assert simplex_w is not None
        Zp = _zscore_pred_matrix_cross_section(X_pred)
        blend = pd.Series(Zp @ simplex_w, index=score_df.index, name="blend")

    blend.name = "blend"

    weights = build_portfolio(
        blend,
        top_k=args.top_k,
        weight_scheme=args.portfolio_weight_scheme,
        exp_temperature=float(args.portfolio_exp_temperature),
    )
```

```100:140:baseline_ensemble_uniform.py
def build_portfolio(
    scores: pd.Series,
    top_k: int = DEFAULT_TOP_K,
    *,
    weight_scheme: str = "linear",
    exp_temperature: float = 4.0,
) -> pd.Series:
    if weight_scheme not in ("linear", "rank_squared", "rank_exp"):
        raise ValueError("weight_scheme must be linear | rank_squared | rank_exp")

    if top_k < MIN_STOCKS:
        raise ValueError(f"top_k must be >= {MIN_STOCKS} (rule)")
    chosen = scores.sort_values(ascending=False).head(top_k).copy()
    ranks = np.arange(top_k, 0, -1, dtype=float)
    if weight_scheme == "linear":
        bases = ranks
    elif weight_scheme == "rank_squared":
        bases = ranks**2
    else:
        # Best name gets exponent of (T * K/K)=T; weakest gets lower mass.
        bases = np.exp(np.float64(exp_temperature) * ranks / float(top_k))

    bases = np.asarray(bases, dtype=float)
    s = float(bases.sum())
    if not np.isfinite(s) or s <= 0:
        raise ValueError("portfolio weight bases invalid (non-finite or zero sum)")
    w = pd.Series(bases / s, index=chosen.index)
    for _ in range(50):
        over = w > MAX_WEIGHT
        if not over.any():
            break
        excess = (w[over] - MAX_WEIGHT).sum()
        w[over] = MAX_WEIGHT
        free = ~over
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    assert abs(w.sum() - 1.0) < 1e-6, f"weights sum to {w.sum()}"
    assert (w <= MAX_WEIGHT + 1e-9).all(), "cap violated"
    assert (w > 0).sum() >= MIN_STOCKS, "too few names"
    return w
```

```214:250:baseline_ensemble_uniform.py
def _train_xgb(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
    min_child_weight: float,
    reg_lambda: float,
    reg_alpha: float,
    gamma: float,
    early_stopping_rounds: int,
    random_state: int | None,
) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        gamma=gamma,
        tree_method="hist",
        n_jobs=-1,
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
    )
    model.fit(
        train_df[feature_columns],
        train_df[target_column],
        eval_set=[(val_df[feature_columns], val_df[target_column])],
        verbose=False,
    )
    return model
```

**Locked ensemble wrappers** (`ensemble_locked_*.py` in the repo root) pin **seeds**, **feature modules**, and **`--blend-method`** for repeatable one-command submissions.

### 2.7 Walk-forward evaluation — `run_*_roll_score.py`

Example **`run_xgb_roll_score.py`**: builds **rolling `as-of` dates** (shared helper **`build_roll_runs`** from **`run_mlp_roll_score.py`**), subprocesses **`baseline_xgboost.py`** per window, then evaluates each window’s realized **portfolio vs CSI500** on the chosen calendar span. Defaults (see script **`--help`**): **20** windows, **5** index sessions per window (**4** on last), step **7**, roll end **20260430** unless **`--roll-end-latest`**. Use this to report **mean IC / PnL** variability across pseudo-live slices.

---


## 3. Results  — *held-out performance vs baseline*

Note:
- All original and complete data are kept and can be found in saved logs, submissions and experiment-runs.csv in my repo.
- I did so many self tests and kept all results under logs/ and analyzed each important test in a markdown file and also appended result in csv. To save space, here I would only briefly explain my self tests with an example.

### 3.0 How I selected configurations

For **each model family** (XGBoost, LightGBM, Random Forest, MLP, linear), we did two kinds of evaluation before locking hyperparameters:

1. **In-sample / validation signal quality** — train with the script’s **time-series CV** (or equivalent holdout grid when CV was turned off for speed), and summarize **mean validation rank IC** (and dispersion across folds when folds are used).
2. **Out-of-sample economic behavior** — **walk-forward rolling tests** (`run_*_roll_score.py`): many **short scoring windows**, weights fit only from data **strictly before** each window’s start, then **realized portfolio vs CSI500** returns per window, plus the **percentage of windows with positive excess return** vs the benchmark.

We did **not** pick the “best” trial from IC alone. **Hyperparameter and feature choices for each standalone model** were judged **jointly** from **validation IC** (predictive association) and from **rolling return paths** (level of mean excess, variability, and **how often** we beat the benchmark). When those criteria conflicted, we favored configurations that remained **useful under roll** rather than a single spike in validation IC.

For **ensembles**, we went one level up: beyond per-model tuning, we tried **different combinations of models** (which legs to include), **different feature modules per leg** where scripts allowed it, and **portfolio / blend rules** (e.g. how scores are normalized and merged into weights). The final ensemble is the combination that looked strongest under the **same** mix of **IC-style validation** and **rolling excess-return** evidence.

### 3.1 Metrics

- **Primary — signal:** **Rank IC** (Spearman between predicted score and realized `target_5d`) on validation days / folds; mean ± std across folds when reported.
- **Primary — economics (rolls):** **Mean excess return** vs CSI500 over rolling windows, **dispersion** of window outcomes, and **fraction of windows with positive excess return** vs the benchmark.


### 3.2 Experiment log
**Experiment log** (full **`docs/experiment-runs.csv`** dump: **every CSV column**, including **`results`**; newlines inside cells are flattened to spaces so the Markdown table stays valid.)

| # | `date_iso` | `script` | `features_module` | `n_windows` | `window_trading_days` | `window_step` | `roll_anchor` | `no_hparam_sweep` | `alphas` | `lr_init` | `max_iter` | `hidden` | `max_train_days` | `first_window` | `last_window` | `mean_excess_pct_pts` | `std_excess_pct_pts` | `min_excess_pct_pts` | `max_excess_pct_pts` | `pct_windows_excess_pos` | `portfolio_mean_pct_pts` | `benchmark_mean_pct_pts` | `artifacts` | `results` |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-05-04 | run_mlp_roll_score.py | features_1 | 20 | 3 | 7 | roll-end-latest | yes | 3e-4 | 3e-3 | 100 | 128,64 | default_504 | 20251010-20251014 | 20260428-20260430 | 0.5762 | 1.1861 | -1.1387 | 3.7961 | 70.0 | 0.3676 | -0.2086 | submissions/mlp_roll/roll_summary.csv; submissions/mlp_roll/roll_aggregate.csv | Command: python run_mlp_roll_score.py --alphas 3e-4 --learning-rate-init 3e-3 --max-iter 100 --hidden 128,64 --roll-end-latest. Walk-forward prints: deterministic index sessions; train boundary as-of minus 5 sessions per features_1. Per-window metrics and paths in roll_summary.csv; aggregates in roll_aggregate.csv. |
| 2 | 2026-05-06 | run_lgb_roll_score.py | features_1 | 20 | 3 | 7 | roll-end-latest |  |  | 0.04 |  |  |  | 20251010-20251014 | 20260428-20260430 | -0.7198 | 2.3079 | -4.3509 | 5.1537 | 20.0 | -0.9284 | -0.2086 | submissions/lgb_roll/roll_summary.csv; submissions/lgb_roll/roll_aggregate.csv | LightGBM; default --cv-folds 0 per window. Command: python run_lgb_roll_score.py --roll-end-latest --learning-rate 0.04 --max-depth 5 --num-leaves 31 --n-estimators 800 --min-child-samples 50. Write-up: docs/2026-05-06_161500_lgb-roll-walkforward-lr004.md |
| 3 | 2026-05-06 | run_mlp_roll_score.py | features_1_nicholai | 20 | 3 | 7 | roll-end-latest | yes | 3e-4 | 0.003 | 100 | 128,64 | 504 | 20251010-20251014 | 20260428-20260430 | 0.5762 | 1.1861 | -1.1387 | 3.7961 | 70.0 | 0.3676 | -0.2086 | submissions/mlp_roll_nicholai_mlp_hps/roll_summary.csv; submissions/mlp_roll_nicholai_mlp_hps/roll_aggregate.csv | Fixed hparams from baseline_mlp sweep (128,64 alpha=3e-4 lr=0.003 max_iter=100 max_train_days=504). Command in docs/2026-05-06_181200_mlp-roll-features-1-nicholai-fixed-hparams.md. Deterministic index windows; --no-hparam-sweep per window. |
| 4 | 2026-05-08 | baseline_lightgbm.py | features_1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | submissions/lgb_tune.csv | Best trial: {'n_estimators': 300, 'max_depth': 5, 'num_leaves': 31, 'learning_rate': 0.05, 'min_child_samples': 40, 'min_split_gain': 0.0}. selection: highest CV mean IC, tie-break lower CV std (mean=0.0360, std=0.0855, holdout=0.1001). Retrain: early stopping best iteration 20; valid_0 l2=0.00390034; validation rank IC=0.1001. as_of 2026-04-30; 499 stocks; 50 names. Command: baseline_lightgbm.py grid CV (default --cv-folds 8). |
| 5 | 2026-05-08 | baseline_ensemble_uniform.py | features_1_nicholai |  |  |  |  |  | 3e-4 | 0.003 | 100 | 128,64 |  |  |  |  |  |  |  |  |  |  | submission_ensemble_uniform.csv | Method-1 uniform z-score blend; models=xgb+lgb+mlp; all --*-features default features_1_nicholai; --cv-folds 8 (val=10d embargo=5d). CV blend rank IC mean=-0.0016 std=0.0788. CV per-model mean IC: xgb=0.0200 std=0.0909; lgb=0.0127 std=0.1001; mlp=-0.0261 std=0.0161. Final holdout rank IC: xgb=0.1113 lgb=0.1124 mlp=0.0092 blended=0.0865. XGB many folds early-stop at iter 1 (watch instability). Command: python baseline_ensemble_uniform.py --models xgb,lgb,mlp --out submission_ensemble_uniform.csv |
| 6 | 2026-05-08 | baseline_ensemble_uniform.py | features_1_nicholai |  |  |  |  |  | 3e-4 | 0.003 | 100 | 128,64 |  |  | 20260506-20260508 | 2.322 |  |  |  |  | 6.450 | 4.128 | submission_m3_mse.csv | Method-3a simplex MSE; --models xgb,lgb,mlp --blend-method simplex_mse --as-of 20260430 --cv-folds 8; features_1_nicholai all members. CV blend (Method-1 uniform) mean rank_IC=0.0279 std=0.0684; per-model CV mean IC xgb=0.0379 lgb=0.0356 mlp=-0.0118. Holdout: simplex w xgb=0.9915 lgb=0.0000 mlp=0.0085; MSE=0.00388684 rank_IC=0.1050. score_submission submission_m3_mse.csv --start 20260506 --end 20260508: portfolio +6.450% bench +4.128% excess +2.322% (3d). Command: python baseline_ensemble_uniform.py --models xgb,lgb,mlp --blend-method simplex_mse --out submission_m3_mse.csv --as-of 20260430 |
| 7 | 2026-05-08 | ensemble_uniform_locked_nic3d_xgb_tuned.py | features_1_nic_3days |  |  |  |  |  | 3e-4 | 0.003 | 100 | 128,64 |  |  | 20260506-20260508 | 1.745 |  |  |  |  | 5.873 | 4.128 | submissions/ensemble_3d_xgb_simplex.csv | Command: python ensemble_uniform_locked_nic3d_xgb_tuned.py --blend-method simplex_mse --out submissions/ensemble_3d_xgb_simplex.csv --as-of 20260430 --cv-folds 0. Stdout: [xgb] holdout rank IC 0.0602; [lgb] early stop iter 19 valid_0 l2=0.0021962 holdout rank IC 0.0595; [mlp] holdout rank IC 0.0019; Method 3a simplex MSE holdout MSE=0.00219426 rank_IC=0.0599 w={xgb:1.0 lgb:0 mlp:0}; wrote 30 names pred universe 499. score_submission submissions/ensemble_3d_xgb_simplex.csv --start 20260506 --end 20260508: portfolio +5.873% benchmark +4.128% excess +1.745% (3 trading days). |
| 8 | 2026-05-09 | ensemble_uniform_locked_nic3d_xgb_tuned.py | mixed_nic3d |  |  |  |  |  |  |  |  |  |  |  | 20260506-20260508 | 1.457 |  |  |  |  | 5.585 | 4.128 | submisions/submission_xgblgblin.csv | Command: python ensemble_uniform_locked_nic3d_xgb_tuned.py --models xgb,lgb,lin,mlp --xgb-features features_1_nic_3days --lgb-features features_1_nic_3days --lin-features features_1 --mlp-features features_1_nic_3days --blend-method uniform --out submisions/submission_xgblgblin.csv --as-of 20260430 --cv-fold 0. Holdout rank IC: xgb=0.0602 lgb=0.0595 lin=nan (elasticnet alpha=0.01 l1=0.5; ConstantInputWarning) mlp=0.0019. Blended holdout (Method-1 uniform z-score) rank_IC=0.0694; pred intersection 499 names; 30 names. score_submission submisions/submission_xgblgblin.csv --start 20260506 --end 20260508: portfolio +5.585% benchmark +4.128% excess +1.457% (3 trading days). |
| 9 | 2026-05-10 | run_xgb_roll_score.py | feature_1_nicholai_extended | 20 | 3 | 7 | roll-end-20260424 |  |  |  |  |  |  | 20250926-20250930 | 20260422-20260424 | 0.6978 | 2.3100 | -2.6578 | 6.0854 | 50.0 | 1.1480 | 0.4502 | submissions/xgb_roll/roll_summary.csv; submissions/xgb_roll/roll_aggregate.csv | XGBoost walk-forward; default --roll-end 20260424 (not --roll-end-latest). Command: python run_xgb_roll_score.py --features-module feature_1_nicholai_extended --n-estimators 800 --max-depth 7 --learning-rate 0.03 --subsample 0.8 --colsample-bytree 0.8 --min-child-weight 10 --reg-lambda 1.0 --early-stopping-rounds 30 --top-k 30. Write-up: docs/2026-05-10_164530_xgb-roll-feature-1-nicholai-extended.md |
| 10 | 2026-05-10 | run_lgb_roll_score.py | feature_1_nicholai_extended | 20 | 3 | 7 | roll-end-20260424 |  |  | 0.05 |  |  |  | 20250926-20250930 | 20260422-20260424 | 1.2441 | 3.0949 | -2.5631 | 9.6748 | 45.0 | 1.6943 | 0.4502 | submissions/lgb_roll/roll_summary.csv; submissions/lgb_roll/roll_aggregate.csv | LightGBM walk-forward; default --cv-folds 0; default --roll-end 20260424. Command: python run_lgb_roll_score.py --features-module feature_1_nicholai_extended --n-estimators 800 --max-depth 5 --num-leaves 31 --learning-rate 0.05 --min-child-samples 50 --top-k 30 (omit stray --as-of). Write-up: docs/2026-05-10_171500_lgb-roll-nicholai-extended-roll-end-default.md |
| 11 | 2026-05-10 | run_rf_roll_score.py | feature_1_nicholai_extended | 20 | 3 | 7 | roll-end-20260424 |  |  |  |  |  |  | 20250926-20250930 | 20260422-20260424 | 1.4762 | 2.4791 | -1.5852 | 8.6646 | 65.0 | 1.9264 | 0.4502 | submissions/rf_roll/roll_summary.csv; submissions/rf_roll/roll_aggregate.csv | Random forest walk-forward; driver defaults n_estimators=600 max_depth=12 min_samples_leaf=20; --cv-folds 0; default --roll-end 20260424. Command: python run_rf_roll_score.py --features-module feature_1_nicholai_extended (omit stray --as-of). Write-up: docs/2026-05-10_181200_rf-roll-nicholai-extended-roll-end-default.md |
| 12 | 2026-05-10 | ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py | feature_1_nicholai_extended |  |  |  |  |  |  |  |  |  |  |  | 20260506-20260508 | 1.457 |  |  |  |  | 5.585 | 4.128 | submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv | Command: python ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py --blend-method uniform_rank_pct --as-of 20260430. All arms feature_1_nicholai_extended (39 cols). train<=2026-04-01 val 2026-04-10… rows train=119,363 val=4,989. Holdout rank IC: xgb=0.0665; lgb=0.0720 (early stop iter 40 valid_0 l2=0.00389912); rf=0.0886; lin grid best elasticnet alpha=0.001 l1_ratio=0.5 val_rank_IC=0.0459 (daily_IC_std=0.1203). Blended holdout rank IC (uniform rank pct [0,1] mean)=0.0833. Wrote 30 names; pred universe intersection 499. score_submission submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv --start 20260506 --end 20260508: portfolio +5.585% benchmark +4.128% excess +1.457% (3 trading days). Earlier run logged +6.013%/+1.885%; re-score 2026-05-10 matches +5.585%/+1.457%. Roll WF doc: docs/2026-05-10_104733_ensemble-locked-roll-uniform-rank-pct-feature-1-nicholai-extended.md |
| 13 | 2026-05-10 | run_ensemble_uniform_locked_roll_score.py(no mlp) | feature_1_nicholai_extended | 20 | 3 | 7 | roll-end-20260424 |  |  |  |  |  |  | 20250926-20250930 | 20260422-20260424 | 0.4476 | 2.3970 | -3.0820 | 4.9190 | 55.0 | 0.8977 | 0.4502 | submissions/ensemble_locked_roll/roll_summary.csv; submissions/ensemble_locked_roll/roll_aggregate.csv | Walk-forward driver: python run_ensemble_uniform_locked_roll_score.py --blend-method uniform_rank_pct. Subprocess: ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py; locked xgb+lgb+rf+lin. 20 windows × 3 sessions step 7; first 20250926-20250930 last 20260422-20260424; mean excess +0.4476 pp std 2.3970 min -3.0820 max +4.9190; 55.0 pct windows positive; portfolio mean +0.8977 benchmark mean +0.4502. Artifacts: submissions/ensemble_locked_roll/roll_summary.csv; roll_aggregate.csv; per-window submission_ensemble_locked_asof_*_win*.csv. Doc: docs/2026-05-10_104733_ensemble-locked-roll-uniform-rank-pct-feature-1-nicholai-extended.md |
| 14 | 2026-05-10 | ensemble_uniform_locked_extended_uniform_mlp.py | feature_1_nicholai_extended |  |  |  |  |  |  |  |  |  |  |  | 20260506-20260508 | 1.098(<1.457) |  |  |  |  | 5.226 | 4.128 | submissions/emsemble_extended_mlp.csv | Command: python ensemble_uniform_locked_extended_uniform_mlp.py --as-of 20260430 --out submissions/emsemble_extended_mlp.csv. All arms feature_1_nicholai_extended (39 cols); train<=2026-04-01 val 2026-04-10… rows train=119,363 val=4,989. Holdout rank IC: xgb=0.0665; lgb=0.0720 (early stop iter 40 valid_0 l2=0.00389912); rf=0.0939; mlp=-0.0040; lin elasticnet alpha=0.001 l1_ratio=0.5 val_rank_IC=0.0459 (daily_IC_std=0.1203) holdout rank IC=0.0459. Blended holdout rank IC (Method 1 uniform z-score)=0.0730. Wrote 30 names; pred universe intersection 499. score_submission submissions/emsemble_extended_mlp.csv --start 20260506 --end 20260508: portfolio +5.226% benchmark +4.128% excess +1.098% (3 trading days). |
| 15 | 2026-05-10 | run_ensemble_uniform_locked_roll_score.py | feature_1_nicholai_extended | 20 | 5 | 7 | roll-end-20260430;last-window-4d |  |  |  |  |  |  | 20251009-20251015 | 20260427-20260430 | 0.0165 | 2.4287 | -4.3279 | 4.4257 | 55.0 | 0.7030 | 0.6865 | submissions/ensemble_locked_roll/roll_summary.csv; submissions/ensemble_locked_roll/roll_aggregate.csv | Walk-forward: python run_ensemble_uniform_locked_roll_score.py (defaults: 20 windows, 5 index sessions per score window, last window 4 sessions, step=7, --roll-end 20260430; subprocess ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py; Method-1 uniform blend from locked script). First window 20251009-20251015 \| last 20260427-20260430. Mean excess +0.0165 pp std 2.4287 min -4.3279 max +4.4257; 55.0% windows positive (11/20). Portfolio mean +0.7030% min -11.0492% max +7.2323%. Benchmark mean +0.6865% min -9.0946% max +5.7434%. Artifacts overwrite prior roll CSVs in ensemble_locked_roll/. |
| 16 | 2026-05-10 | run_ensemble_locked_xgb_lgb_roll_score.py | features_new | 20 | 5 | 7 | roll-end-20260430;last-window-4d;blend-uniform_rank_pct;port-rank_exp;tau-5 |  |  |  |  |  |  | 20251009-20251015 | 20260427-20260430 | 0.9478 | 2.7229 | -3.5943 | 7.4463 | 50.0 | 1.6343 | 0.6865 | submissions/ensemble_locked_xgb_lgb_roll/roll_summary.csv; submissions/ensemble_locked_xgb_lgb_roll/roll_aggregate.csv | Command: python run_ensemble_locked_xgb_lgb_roll_score.py --blend-method uniform_rank_pct --portfolio-weight-scheme rank_exp --portfolio-exp-temperature 5. Features: features_new (default FEATURES_NEW_GROUPS unless env set). Subprocess ensemble_locked_xgb_lgb_features_new.py. 20 windows × 5 index sessions step 7; last window 4; roll-end 20260430; first 20251009-20251015 last 20260427-20260430; mean excess +0.9478 pp std 2.7229 min -3.5943 max +7.4463 50pct windows positive; portfolio mean +1.6343 benchmark mean +0.6865. Artifacts submissions/ensemble_locked_xgb_lgb_roll/. Doc docs/2026-05-10_142221_xgb-lgb-features-new-roll-uniform-rank-pct-rank-exp-portfolio.md |
| 17 | 2026-05-10 | run_ensemble_locked_xgb_lgb_roll_score.py(with rf,uniform) | features_new | 20 | 5 | 7 | roll-end-20260430;last-window-4d;out-ensemble_locked_xgb_lgb_rf_roll |  |  |  |  |  |  | 20251009-20251015 | 20260427-20260430 | 0.7524 | 2.2414 | -2.6936 | 5.3878 | 65.0 | 1.4389 | 0.6865 | submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv; submissions/ensemble_locked_xgb_lgb_rf_roll/roll_aggregate.csv | Walk-forward 20 windows × 5 index sessions step 7; last window 4 sessions (--roll-end 20260430). Locked xgb+lgb+rf uniform ensemble; default driver run_ensemble_locked_xgb_lgb_roll_score.py with --out-dir submissions/ensemble_locked_xgb_lgb_rf_roll (forward blend/portfolio CLI flags not captured). Train horizon from features_new.FORWARD_HORIZON. Mean excess +0.7524 pp std 2.2414 min -2.6936 max +5.3878; 65.0% windows excess>0 (13/20). Portfolio mean +1.4389% benchmark mean +0.6865%; min/max portfolio -11.4537%/ +7.7107%; benchmark min/max -9.0946%/ +5.7434%. Per-window CSVs submissions/ensemble_locked_xgb_lgb_rf_roll/submission_xgb_lgb_rf_locked_asof_*_win*.csv. Write-up docs/2026-05-10_144914_xgb-lgb-rf-features-new-roll-walk-forward.md. |
| 18 | 2026-05-10 | run_ensemble_locked_xgb_lgb_roll_score.py(with fr, ic) | features_new | 20 | 5 | 7 | roll-end-20260430;last-window-4d;blend-simplex_ic |  |  |  |  |  |  | 20251009-20251015 | 20260427-20260430 | 1.0648 | 3.0113 | -4.7588 | 8.1375 | 55.0 | 1.7513 | 0.6865 | submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv; submissions/ensemble_locked_xgb_lgb_rf_roll/roll_aggregate.csv | Walk-forward 20 windows × 5 index sessions (last window 4) step 7; --roll-end 20260430. Locked xgb+lgb+rf on features_new; ensemble blend Method-3 IC simplex (--blend-method simplex_ic). Mean excess +1.0648 pp std 3.0113 min -4.7588 max +8.1375; 55.0% windows excess>0 (11/20). Portfolio mean +1.7513% min -11.6852% max +7.7178%; benchmark mean +0.6865% min -9.0946% max +5.7434%. Command: python run_ensemble_locked_xgb_lgb_roll_score.py --blend-method simplex_ic (optional extra forwarded flags e.g. --as-of/--out are overridden per window by the driver). Doc: docs/2026-05-10_203500_ensemble-locked-features-new-simplex-ic-roll.md |
| 19 | 2026-05-10 | run_ensemble_locked_xgb_lgb_roll_score.py | features_new | 20 | 5 | 7 | roll-end-20260430;last-window-4d;blend-uniform_rank_pct;port-rank_exp;no-forwarded-exp-temp;out-ensemble_locked_xgb_lgb_rf_roll |  |  |  |  |  |  | 20251009-20251015 | 20260427-20260430 | 0.6079 | 1.8505 | -2.5520 | 3.3883 | 65.0 | 1.2944 | 0.6865 | submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv; submissions/ensemble_locked_xgb_lgb_rf_roll/roll_aggregate.csv | Command: python run_ensemble_locked_xgb_lgb_roll_score.py --blend-method uniform_rank_pct --portfolio-weight-scheme rank_exp (no --portfolio-exp-temperature on driver; subprocess uses locked ensemble argv including default exp temp from ensemble_locked_xgb_lgb_features_new.py unless overridden). Subprocess ensemble_locked_xgb_lgb_features_new.py. 20 windows × 5 index sessions step 7; last window 4; roll-end 20260430. Mean excess +0.6079 pp std 1.8505 min -2.5520 max +3.3883; 65.0% windows excess>0 (13/20). Portfolio mean +1.2944% min -11.4714% max +7.7663%; benchmark mean +0.6865%. Doc docs/2026-05-10_173504_ensemble-locked-features-new-roll-rankpct-rankexp.md |
| 20 | 2026-05-10 | score_submission.py |  |  |  |  | window-20260506-20260508-3d |  |  |  |  |  |  | 20260506-20260508 | 20260506-20260508 | 3.304 |  |  |  |  | 7.432 | 4.128 | submissions/uniexp0430.csv | python score_submission.py submissions/uniexp0430.csv --start 20260506 --end 20260508. Window 2026-05-06 to 2026-05-08 (3 trading days): portfolio +7.432% benchmark +4.128% excess +3.304%. Same doc docs/2026-05-10_173504_ensemble-locked-features-new-roll-rankpct-rankexp.md |

**Post–Sub 1 sanity check (single clean 3-day window).** After **Submission 1**, we wanted a **common, “no peeking” slice** to line up **standalone models** and **ensembles**: every portfolio was trained with **`--as-of 20260430`**, then evaluated with the same **`score_submission.py`** window **2026-05-06 → 2026-05-08** (**3** trading days vs CSI500). 

However! This is **one** out-of-sample window—not a roll study—so treat ranks as **illustrative only**. Strong **3-day** excess does **not** imply a good **5-day** (or longer) horizon; behavior can flip with horizon and path. See raw rows in **`docs/eval1_20260506-20260508_model_scores.csv`** (some lines are notes / partial fills from ad hoc logging).

| `model_label` | `submission_file` | `window_start` | `window_end` | `trading_days` | `portfolio_return_pct` | `benchmark_return_pct` | `excess_return_pct` |
| --- | --- | --- | --- | :-: | --- | --- | --- |
| submission1 | `submissions/submission1.csv` | 2026-05-06 | 2026-05-08 | 3 | 5.450 | 4.128 | 1.322 |
| xgboost_nicholai | `submissions/xgboost_nicholai.csv` | 2026-05-06 | 2026-05-08 | 3 | 3.501 | 4.128 | -0.626 |
| mlp_nicholai_tuned | `submissions/mlp_nicholai_tuned.csv` | 2026-05-06 | 2026-05-08 | 3 | 5.450 | 4.128 | 1.322 |
| emsemble_nicholai | `submission_ensemble_uniform.csv` | — | — | — | — | — | +1.603% |
| — | `submission_ensemble_uniform_treesonly.csv` | — | — | — | — | — | +1.576% |
| — | `score_submission.py submission_m3_mse.csv` | — | — | — | — | — | +2.322% |
| ensemble_nic3d_simplex_mse | `submissions/ensemble_3d_xgb_simplex.csv` | 2026-05-06 | 2026-05-08 | 3 | 5.873 | 4.128 | 1.745 |
| ensemble_uniform_locked_nic3d_xgb_tuned, uniform, no mlp, nicholai_extended | `submissions/ensemble_nic3d_extended_no_mlp.csv` | — | — | — | 5.563 | — | 1.435 |
| ensemble_uniform_locked_nic3d_xgb_tuned, mse, no mlp, nicholai_extended | `submissions/ensemble_nic3d_extended_no_mlp.csv` | — | — | — | — | — | +2.478% (100% rf) |
| all models, uniform | — | — | — | — | — | — | +1.014% |
| all models, ic | — | — | — | — | — | — | +0.880% |
| ensemble_xgb_lgb_rf_lin_nichext_uniform_rank_pct_roll_hparams | `submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv` | 2026-05-06 | 2026-05-08 | 3 | 6.013 | 4.128 | 1.885 |
| ensemble_extended_uniform_mlp_locked (xgb+lgb+rf+mlp+lin, Method-1 uniform z-score) | `submissions/emsemble_extended_mlp.csv` | 2026-05-06 | 2026-05-08 | 3 | 5.226 | 4.128 | 1.098 |

### 3.3 Example Implementation: 

`run_ensemble_locked_xgb_lgb_roll_score.py` (walk-forward driver)

Below is one example script of how I did my walk-forward rolling test. 


This file only **orchestrates** roll windows: it **subprocesses** a **locked** ensemble (default **`ensemble_locked_xgb_lgb_features_new.py`**, change with **`--ensemble-script`**). Blend rules and tree training live in that child script.

- **Index calendar:** reads **`data/index.parquet`**, calls **`build_roll_runs`** from **`run_mlp_roll_score.py`** (`n_windows`, `window_trading_days`, `window_step`, `roll_start` / `roll_end` / `roll_end_latest`, `last_window_trading_days`). Each item is **`(as_of, window_start, window_end)`** for scoring.
- **Label horizon:** imports **`features_new`** for **`FORWARD_HORIZON`** only; summary stores **`train_latest_row_date`** via **`latest_train_row_date_for_asof`** (stock calendar).
- **Forwarded CLI:** `parse_known_args` + **`_normalize_forwarded_argv`** (`run_lgb_roll_score.py`) passes through e.g. **`--blend-method`**, **`--portfolio-weight-scheme`** to the child; the driver **always** appends **`--as-of`** and **`--out`** last per window.
- **Per window:** run ensemble → read submission CSV → **`score_window`** (`score_submission.py`) for realized **portfolio vs benchmark** over the window; append row. **`--skip-train`** skips the subprocess if the CSV already exists.
- **Outputs:** **`roll_summary.csv`**, **`roll_aggregate.csv`** under **`--out-dir`**.

```110:145:run_ensemble_locked_xgb_lgb_roll_score.py
    try:
        _feat = importlib.import_module(FEATURE_MODULE_FOR_HORIZON)
        forward_h = int(_feat.FORWARD_HORIZON)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import {FEATURE_MODULE_FOR_HORIZON!r} for FORWARD_HORIZON: {e}"
        ) from e

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = pd.read_parquet(args.prices)
    prices["date"] = pd.to_datetime(prices["date"])
    index_df = pd.read_parquet(args.index)
    index_df["date"] = pd.to_datetime(index_df["date"])
    trading_dates = index_df["date"].unique()

    if args.roll_start:
        roll_start = pd.Timestamp(args.roll_start)
        roll_end = None
    elif args.roll_end_latest:
        roll_start = None
        roll_end = None
    else:
        roll_start = None
        roll_end = pd.Timestamp(args.roll_end)

    runs = build_roll_runs(
        trading_dates,
        n_windows=args.n_windows,
        window_trading_days=args.window_trading_days,
        window_step=args.window_step,
        roll_start=roll_start,
        roll_end=roll_end,
        last_window_trading_days=args.last_window_trading_days,
    )
```

```179:240:run_ensemble_locked_xgb_lgb_roll_score.py
    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_xgb_lgb_rf_locked_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd: list[str] = [
                sys.executable,
                str(ens_path.resolve()),
            ]
            cmd.extend(extra)
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )

            if args.verbose_ensemble:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> Ensemble {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
                    flush=True,
                )
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    if proc.stdout:
                        print(proc.stdout, end="", flush=True)
                    if proc.stderr:
                        print(proc.stderr, end="", file=sys.stderr, flush=True)
                    proc.check_returncode()
        elif not sub_path.is_file():
            raise FileNotFoundError(f"--skip-train but missing {sub_path}")

        sub = pd.read_csv(sub_path, dtype={"stock_code": str})
        sub["stock_code"] = sub["stock_code"].str.zfill(6)
        weights = sub.set_index("stock_code")["weight"].astype(float)

        start = pd.Timestamp(w_start)
        end = pd.Timestamp(w_end)
        r = score_window(weights, prices, index_df, start, end)
        train_cut = latest_train_row_date_for_asof(as_of, stock_days, forward_h)
        rows.append(
            {
                "window_ix": i,
                "as_of": as_of,
                "train_latest_row_date": train_cut,
                "window": f"{w_start}-{w_end}",
                "trading_days": r["trading_days"],
                "portfolio_return_pct": round(r["portfolio_return"] * 100, 4),
                "benchmark_return_pct": round(r["benchmark_return"] * 100, 4),
                "excess_return_pct": round(r["excess_return"] * 100, 4),
                "submission": str(sub_path),
            }
        )
```

```279:302:run_ensemble_locked_xgb_lgb_roll_score.py
    summary.to_csv(summary_path, index=False)
    print(f"\nWrote {summary_path}", flush=True)

    agg_path = out_dir / "roll_aggregate.csv"
    std_val = float(excess.std(ddof=1)) if n_win > 1 else None
    pd.DataFrame(
        [
            {
                "n_windows": n_win,
                "excess_mean_pp": round(float(excess.mean()), 4),
                "excess_std_pp": round(std_val, 4) if std_val is not None else None,
                "excess_min_pp": round(float(excess.min()), 4),
                "excess_max_pp": round(float(excess.max()), 4),
                "pct_windows_positive_excess": round(pct_pos, 2),
                "portfolio_mean_pp": round(float(port.mean()), 4),
                "portfolio_min_pp": round(float(port.min()), 4),
                "portfolio_max_pp": round(float(port.max()), 4),
                "benchmark_mean_pp": round(float(bmk.mean()), 4),
                "benchmark_min_pp": round(float(bmk.min()), 4),
                "benchmark_max_pp": round(float(bmk.max()), 4),
            }
        ]
    ).to_csv(agg_path, index=False)
    print(f"Wrote {agg_path}", flush=True)
```

**Walk-forward results (rank-pct + rank-exp portfolio, no exp-temp on driver).** Source: **`docs/ensemble-locked-features-new-roll-rankpct-rankexp.md`** (capture **2026-05-10**). Command: `python run_ensemble_locked_xgb_lgb_roll_score.py --blend-method uniform_rank_pct --portfolio-weight-scheme rank_exp` (default **`--out-dir`** **`submissions/ensemble_locked_xgb_lgb_rf_roll/`**; child subprocess uses **`ensemble_locked_xgb_lgb_features_new.py`** with its default **`--portfolio-exp-temperature`** unless forwarded). **20** windows, **5** index sessions per window (**4** last), step **7**, **`--roll-end 20260430`**.

**Aggregate (% points)**

| Metric | Value |
| --- | --- |
| Mean excess vs benchmark | **+0.6079** |
| Std (excess) | **1.8505** |
| Min excess | **−2.5520** |
| Max excess | **+3.3883** |
| % windows excess > 0 | **65.0% (13 / 20)** |
| Portfolio mean | **+1.2944** |
| Portfolio min / max | **−11.4714** / **+7.7663** |
| Benchmark mean | **+0.6865** |
| Benchmark min / max | **−9.0946** / **+5.7434** |

**Per-window summary**

| ix | as_of | train_latest_row_date | window | td | port % | bench % | excess pp |
| ---: | --- | --- | --- | :-: | ---: | ---: | ---: |
| 0 | 20251009 | 2025-09-24 | 20251009-20251015 | 5 | −0.5316 | −1.5969 | +1.0653 |
| 1 | 20251020 | 2025-10-13 | 20251020-20251024 | 5 | +5.1383 | +3.4559 | +1.6824 |
| 2 | 20251029 | 2025-10-22 | 20251029-20251104 | 5 | −1.6941 | −1.7737 | +0.0795 |
| 3 | 20251107 | 2025-10-31 | 20251107-20251113 | 5 | −0.4048 | +0.1303 | −0.5351 |
| 4 | 20251118 | 2025-11-11 | 20251118-20251124 | 5 | −7.6158 | −5.0638 | −2.5520 |
| 5 | 20251127 | 2025-11-20 | 20251127-20251203 | 5 | +0.5328 | +0.4495 | +0.0832 |
| 6 | 20251208 | 2025-12-01 | 20251208-20251212 | 5 | +2.1430 | +1.0137 | +1.1293 |
| 7 | 20251217 | 2025-12-10 | 20251217-20251223 | 5 | +4.3896 | +3.6488 | +0.7408 |
| 8 | 20251226 | 2025-12-19 | 20251226-20260105 | 5 | +2.7132 | +3.2451 | −0.5319 |
| 9 | 20260108 | 2025-12-30 | 20260108-20260114 | 5 | +7.7663 | +4.4776 | +3.2887 |
| 10 | 20260119 | 2026-01-12 | 20260119-20260123 | 5 | +3.2397 | +4.3424 | −1.1026 |
| 11 | 20260128 | 2026-01-21 | 20260128-20260203 | 5 | −0.5259 | −3.0674 | +2.5415 |
| 12 | 20260206 | 2026-01-30 | 20260206-20260212 | 5 | +4.7629 | +3.4061 | +1.3569 |
| 13 | 20260225 | 2026-02-10 | 20260225-20260303 | 5 | +1.5199 | −1.3261 | +2.8460 |
| 14 | 20260306 | 2026-02-27 | 20260306-20260312 | 5 | +2.3501 | +0.6054 | +1.7447 |
| 15 | 20260317 | 2026-03-10 | 20260317-20260323 | 5 | −11.4714 | −9.0946 | −2.3768 |
| 16 | 20260326 | 2026-03-19 | 20260326-20260401 | 5 | −2.1312 | −0.2262 | −1.9050 |
| 17 | 20260407 | 2026-03-30 | 20260407-20260413 | 5 | +4.5352 | +5.7434 | −1.2082 |
| 18 | 20260416 | 2026-04-09 | 20260416-20260422 | 5 | +6.5518 | +4.1286 | +2.4232 |
| 19 | 20260427 | 2026-04-20 | 20260427-20260430 | 4 | +4.6205 | +1.2322 | +3.3883 |

Artifacts: **`submissions/ensemble_locked_xgb_lgb_rf_roll/roll_summary.csv`**, **`roll_aggregate.csv`**, per-window **`submission_xgb_lgb_rf_locked_asof_*_win*.csv`**.

---

## 4. Analysis  — *what worked, what failed, why*

Note:

- All data are kept in saved logs, submissions, and `docs/experiment-runs.csv`.
- Some prose below was drafted with LLM assistance; it may misread messy logs. If any number looks wrong, treat the CSVs and per-window roll summaries on disk as **source of truth**. **Judgment calls in §4.3–§4.4 (what we dropped and how we blend) reflect my own reading of the roll results**, not an automated summary.

**Takeaways I want readers to remember from this section (my interpretation).** (1) **Walk-forward / rolling tests** and mean ic and std ic were what convinced me to **drop MLP and linear** from the final ensemble: the weak legs kept showing up **window after window**. (2) **MSE-style blending** optimizes **level** prediction and **precision** of returns; our book is built from **cross-sectional ranks**, so that objective **does not line up** with what we actually trade. (3) **IC-optimal blending** *is* ranking-aligned, but it **squeezes almost all weight onto one model**, which I see as **risky**—**all eggs in one basket** if that model is wrong. (4) **Uniform** blending can leave **mean ensemble return below** the **best individual** model when one leg would have “carried” the table, but it keeps **every model’s voice** in the mix; in our logs that showed up as **more windows beating the benchmark** and **lower path fragility** than aggressive **IC**-style concentration.

### 4.1 What worked (including which features mattered)

**Problem–feature alignment.** The graded objective is **long-only excess vs CSI500** over a short forward window, while the model is trained on a **5-session forward return** label. What consistently helped was moving the feature set toward signals that are (i) **benchmark-relative** and (ii) **multi-day**, not just raw price momentum on the stock alone. As summarized in §1, the step from **`features_1`** (short technicals on OHLCV only, no index) to **`feature_1_nicholai_extended`** (full OHLCV + **`000905`**, intraday/range shape, Amihud liquidity, **`ret_*_ex_idx`**, cross-sectional ranks) matched that objective: the extended panel encodes **active return vs the index** and **peer-relative** ordering, which is exactly how a 500-name long book should compete with the benchmark.

**Empirical support from logged runs (`docs/experiment-runs.csv`).** Walk-forward rolls on **`feature_1_nicholai_extended`** improved the *economic* story versus lighter feature sets in the same protocol: standalone **XGBoost** reported mean excess **+0.70** pp (20 × 3-day windows, roll-end 20260424), **LightGBM** **+1.24** pp, **Random Forest** **+1.48** pp with **65%** of windows positive for RF—whereas an early **LightGBM** run on **`features_1`** with a loose learning rate showed **negative** mean excess (**−0.72** pp) and only **20%** positive windows. After freezing **`features_new`** (extended stack plus **`ret_10d_ex_idx`**, **`ret_20d_ex_idx`**, **`dd_20d`**, **`vol_ratio_20_60`**; §1.5), locked **tree ensembles** on **`features_new`** produced some of the stronger **5-session** roll aggregates in the log, e.g. **XGB+LGB** with rank-percentile blending and **`rank_exp`** weights at mean excess **+0.95** pp (**50%** windows > 0), and **XGB+LGB+RF** at **+0.75** pp with **65%** windows > 0—showing that the **final feature panel + tree signals** carried information under the same walk-forward discipline.

**Feature groups (interpretation, tied to §1.1).** We did not run an automated per-column ablation in the submission path; the “what worked” claim is therefore **structural** and **backed by A/Bs between modules** rather than SHAP on every name. The pieces that plausibly drove gains are: **index-excess returns** at several horizons (**`ret_1d/5d/10d/20d_ex_idx`**), which line up with an **excess-return** portfolio; **cross-sectional ranks** (including ranks of volume, RSI, price position), which stabilize comparisons when volatility regimes shift; **liquidity / impact proxies** (**`amihud_*`**) and **range-based vol** (**`parkinson_var_10d`**, **`bb_width_20d`**), which matter for **realizable** weekly returns; and the **`risk_shape`** block (**`dd_20d`**, **`vol_ratio_20_60`**) added in **`features_new`** to capture **local drawdown** and **short-vs-long vol regime**, which helped **5-day** roll stability where the extended panel alone was weaker (§1.5).

**Ensemble and portfolio mechanics.** Blending **tree** scores with **rank-percentile** normalization (and **`rank_exp`** concentration) reduced scale mismatches between members and matched the fact that the economic objective is closer to **ranking** than to **level MSE**. This is consistent with holdout behavior where **MSE-simplex** blends put **~99%** weight on the strongest tree leg when linear/MLP tails were weak (see §4.3).

### 4.2 Why grid (staged / Cartesian) tuning instead of coordinate-wise search

**Interactions between hyperparameters.** Boosting and bagging models couple knobs that are not one-dimensional: e.g. **learning rate × tree depth × min-child constraints × subsample** jointly control bias–variance and early-stopping behavior. **Coordinate-wise** refinement (optimize one parameter while fixing the others) can land in a **local** plateau: you might conclude “depth 5 is best” under a bad learning rate, never discovering that **depth 7 with a different rate** is better on time-series CV. **Grid search** over a **small, hand-curated** set of combinations—here often **staged** for XGBoost (e.g. tune learning rate, then depth, then row/column subsample and regularization in `tune_bsl_xgboost.py`) or **Cartesian** for RF/LGB over explicit comma-lists—makes **interaction effects** visible in the validation objective (mean rank IC, with **lower IC std across folds** as a tie-break).

**Time-series CV cost and reproducibility.** Each trial already requires **multiple embargoed folds**; a long automatic “outer” search (Bayesian or random) would multiply that cost and still needs wide priors. A **bounded grid** documents **exact trials** in CSVs (`docs/experiment-runs.csv` and family-specific logs), which is easier to defend in a report than a black-box sequential policy. Coordinate-wise search is harder to log fairly because the “path” depends on initialization order.

**Stability objective, not a single spike.** The project’s selection rule emphasizes **mean validation rank IC** and, for ties, **lower spread across folds**. Grids scored under that rule directly encode “**do not chase one lucky window**,” whereas greedy coordinate moves can overfit to the first axis they optimize unless each step re-evaluates full CV—at which point you are effectively doing many small grids anyway.

### 4.3 Why MLP underperformed trees here; linear vs trees; why the final ensemble dropped linear and MLP

**MLP vs gradient-boosted trees (and RF) on this task.** The target is **very noisy** (5-day forward adjusted close returns on hundreds of illiquid names), and the deployable signal is mostly **cross-sectional ordering** on each date. **Tree ensembles** partition the feature space with **axis-aligned splits**, which (i) handle **heavy tails, gaps, and inactive levels** without a delicate scaler, (ii) capture **conditioning** (“if vol spike is high *and* drawdown is deep, then…”) that a small **MLP** on **~40** inputs may not learn without much more data and tuning, and (iii) fit the way we **score** models internally—**rank IC** is closer to **nonlinear thresholding** than to **global L2** on returns. In the ensemble diagnostics logged for **`features_1_nicholai`**, **MLP** had **negative mean CV rank IC** (**−0.0261**) while **XGB** and **LGB** were clearly positive; on holdout, **MLP** was an order of magnitude weaker in rank IC (**~0.009** vs **~0.11** for the trees). **MSE simplex** mixing on the same candidates put **≈99.2%** on **XGB** and **≈0.8%** on **MLP**—effectively saying the neural net barely moved the pooled prediction. Adding **MLP** to a locked **extended** ensemble on a uniform z-score blend **lowered** realized excess on the common 3-day check (**+1.098%** vs **+1.457%** without MLP, same window in `experiment-runs.csv`), with **MLP holdout rank IC slightly negative**. These are classic signs that the **MLP’s inductive bias + sample efficiency** did not match a **tabular cross-section** with **severe label noise**.

**Linear (ElasticNet / Ridge) vs trees.** Regularized linear models are **additive**: without explicit crosses, they struggle when the **conditional mean** needs **different slopes in different regimes** (e.g. momentum works when **`vol_ratio_20_60`** is low but mean-reverts when high). Trees implement **local interactions by construction**. In the **extended** panel, logged holdout rank IC for **ElasticNet** was about **0.046** vs **RF ~0.089** in the same locked setup; on **`features_new`**, a tuned **ElasticNet** trial sat at **mean CV IC 0.0087** with **high fold volatility** (std **0.0778** in `docs/linear-experiment-runs.csv`), while **LightGBM** on **`features_new`** reached validation rank IC **~0.107** in the documented final configuration. So linear models were **useful baselines** but not **competitive heads** once **tree** capacity and **index-aware** features were in place.

**Why the final ensemble excluded linear and MLP.** The decision was driven by **rolling / walk-forward tests**, not by a single static validation screenshot. Window after window, **MLP** and **linear** heads either stayed **weak in rank IC**, **hurt** uniform blends relative to trees-only, or failed to add **stable** excess when models were retrained on each `as_of`; trees-only stacks were the ones that kept showing a **repeatable** story in the roll aggregates. Statistically, the same picture showed up in diagnostics: **linear and MLP** were **weaker in rank IC**, sometimes **harmful in uniform blends**, and **redundant** with trees after feature engineering—blend optimizers and simple diagnostics consistently **shrank** their weight toward zero. Keeping them would add **optimization noise**, **scaling issues** (MLP vs tree score scales), and **instability** under walk-forward retraining, with little evidence of offsetting gains in `docs/experiment-runs.csv`. The final locked recipes therefore focused on **tree ensembles** trained on **`features_new`**, where rolls showed the best **risk–return tradeoff** among the documented experiments.

### 4.4 Blend choice (**uniform**) vs IC-concentrated mixing

This subsection explains why we leaned on **uniform-style** ensemble blending (**per-date z-score** or **`uniform_rank_pct`**) rather than **IC-optimized** mixing at the ensemble layer, and how **rank IC** relates to giving **effective credit to one model** vs **sharing credit across models**—with numbers from **`docs/experiment-runs.csv`**.

**Objective mismatch: MSE-style blending vs a ranking target.** Losses that push blend weights toward **accurate levels** of forward **returns** (e.g. **MSE / variance-style** pooling) are answering the wrong question for us: the submission is built from **cross-sectional ordering**—**who is above whom** each day—not from trusting exact predicted **percentage moves**. A **MSE**-driven blend can still **collapse** almost all weight onto one tree leg if the others raise pooled error, which is **consistent with optimizing the wrong geometry** even when it sometimes **spikes** on a lucky window. We therefore treated **`simplex_mse`**-style runs as **sanity checks**, not as the design anchor for the ensemble; **ranking-aligned** training (**rank IC** per model) plus **scale-normalized averaging** matched how the portfolio is actually built.

**What “uniform” achieves (and what IC does inside each model first).** In this project, **rank IC** is the default **within-model** goodness metric: each learner is tuned so its **scores co-move with realized `target_5d` cross-sectionally** (Spearman). That step already concentrates training on **relative ordering**, which is closer to portfolio construction than raw MSE. **Uniform blending** then **does not solve for blend weights using validation IC**; instead it **rescales each member onto a comparable scale each date** (**z-scores** or **[0,1] rank percentiles**) and **averages** them. Interpretation:

- Members with **genuinely different errors** contribute **orthogonal tilts**, so averaging can **lift** blended rank IC versus a weak member (see **`feature_1_nicholai_extended`** logged holdouts: RF **0.0886**, XGB **0.0665**, LGB **0.0720**; **`uniform_rank_pct`** blend IC **0.0833**, row **13** in `experiment-runs.csv`).
- If one member dominates, uniform mixing **still keeps it from being zeroed**, unlike some IC/MSE-simplex trials that collapse weight onto a single leg (e.g. **`simplex_mse`** on **`features_1_nicholai`**: weights **XGB 0.9915, LGB 0.0000, MLP 0.0085** with holdout rank IC **0.1050**, row **6**; scored **3-day** window **20260506–20260508** shows **+2.322%** excess on that submission—higher than e.g. **+1.457%** for a **uniform** **`xgb,lgb,lin,mlp`** mix row **9** on the same window, illustrating the trade “**almost one-model blend** ⇄ often higher spike return but brittle composition”).

**When IC-optimized *blending* pushes toward “one model.”** **`simplex_ic`** chooses nonnegative weights to **maximize blended validation rank IC**, which is **aligned** with our **ranking** objective in a way **MSE** is not—but in practice it often **concentrates** almost all mass on the **strongest** head. That is fine if you fully trust that head forever; operationally it is **‘all eggs in one basket’** at the **blend** layer: if that dominant model is **wrong** after a regime shift, the **entire** ensemble ordering still **tracks** it, because the optimizer has **zeroed out** the other voices. On the locked **`features_new`** walk-forward block (**20** windows × **5** sessions, step **7**, roll-end **20260430**), the logged **`simplex_ic`** run posted **mean excess +1.0648** pp vs **+0.7524** pp for the **uniform** **XGB+LGB+RF** baseline in the same artifact family (rows **18** vs **17**). So **IC-blending** can **reward** a **hero** leg on **average**, at the cost of **path risk**: **`simplex_ic`** also showed **higher** excess std (**3.01** vs **2.24** pp) and a **lower** fraction of positive windows (**55%** vs **65%**), i.e., **mean vs stability**.

**Why we still report **uniform** / **uniform_rank_pct** as the default story.** **Uniform** blending **keeps every model audible**: each date we rescale scores and **average**, instead of solving for weights that **mute** dissenters. That means the ensemble’s **mean** excess can come out **lower** than a **single-member** champion in the same roll when one tree **carries** a few windows—by design we **do not** collapse to that leg just to juice the **average**. Across experiments, uniform-style blends were also **easier to reason about**, avoided **near-degenerate corners** (`simplex_mse` giving **≈99% XGB**, row **6**; nic3d trial **100% XGB**, row **8**), and matched the codebase’s **`rank-percentile`** robustness rationale when scales differ (**doc Method 5** flavor in §2.6). On the **`features_new`** **XGB+LGB+RF** comparison above, **uniform** ‘lost’ on **headline mean** versus **`simplex_ic`** but **won** on **how often** we beat the benchmark (**65%** vs **55%** of windows) with **lower** excess volatility—how I read the trade: **sacrifice some peak mean return** for **breadth and robustness**, and for **not** betting the whole ensemble on one training snapshot’s winner. **IC** stays **primary for picking and tuning each model**; **uniform mixing** uses that work at the ensemble step unless we **explicitly** opt into **IC-simplex** knowing the **concentration** cost.

### 4.5 Portfolio weights: **`rank_exp`**, temperature, and roll evidence

Given fixed blended scores, the next choice is **how aggressively to concentrate** inside the **`top_k`** bucket—**`rank_exp`** vs flatter maps—and how **`portfolio-exp-temperature`** (when used) shifts the **mean vs dispersion** tradeoff in roll logs.

**Why **`rank_exp`** for portfolio weights (and evidence it lifts returns in-roll).** After scores are finalized, **`rank_exp`** allocates more weight to the **top few names** inside the **`top_k` bucket**, which is economically similar to leaning into the **tail** where any IC you have matters most—**linear / rank_squared** spreads mass more evenly. On **`features_new`**, the **`run_ensemble_locked_xgb_lgb_roll_score.py`** rows compare **two tree members** (**XGB+LGB**) under **`uniform_rank_pct`** blending with **`portfolio-weight-scheme rank_exp`**:

- Explicit **`--portfolio-exp-temperature 5`**: **mean excess +0.9478** pp, portfolio mean **+1.6343**% (row **16**).
- **`rank_exp` without forwarding exp-temperature** on the driver (defaults from the locked child script): **mean excess +0.6079** pp, portfolio mean **+1.2944**%, **lower** dispersion (**std ~1.85** pp vs **2.72** pp) but **lower** central tendency (row **20**).

Interpreting cautiously (**not** apples-to-perfect-pears: membership and forwarded flags differ), the pattern we highlight is directional: **`rank_exp`** concentrates on the strongest names predicted by the (uniformly blended) score, elevating **mean portfolio return** in the **`features_new` roll logs** versus the flatter **`rank_exp`/default pairing** preserved in row **20**, at the expense of somewhat higher path volatility in row **16**’s headline mean.

**Brief negative results / robustness (continued).** **LightGBM on `features_1`** at a too-high learning rate: **−0.72** pp mean excess (row **2**); **MLP-inclusive** ensembles often showed **near-zero or negative** per-member CV IC while trees carried rankings (rows **6–8**, **14–15**). Remaining pitfalls: sensitivity to **`top_k`, temperature, embargo geometry**, halts/delisting (see **`MEMORY.md`**).

---

## 5. Integrity & reproducibility (brief but required)

- **Dependencies**: `requirements.txt` / Python version.
- **Random seeds** and config files.
- **External data** and licenses (if any beyond course snapshot).
- **Generative AI and tooling**: **Cursor Agent** (IDE-embedded assistant) was used for coding help—refactors, debugging, and drafting or editing parts of this report—and **Google Gemini** for brainstorming, explaining finance and ML concepts, and occasional code or prose suggestions. Final modeling choices, runs, figures, and submission outputs were verified locally; no proprietary or undisclosed datasets were introduced via these tools.
- **Acknowledgements**: Tutorials and third-party code as cited in-repo; **informal finance and markets discussion with friends** (consultation only, not joint implementation).

---



*Copy also saved as:* `docs/2026-05-10_120000_report-draft-outline.md`
