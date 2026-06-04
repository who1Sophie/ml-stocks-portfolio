# CSI500 portfolio model — report draft outline

Use this as a **skeleton**: replace bracketed prompts with your real choices, numbers, and figures. Target length is often **6–12 pages** including figures/tables (check course limits). Each main section maps **25%** of the report rubric.

**Easier to find:** identical copy at repo root: `REPORT_DRAFT_OUTLINE.md`

---

## 0. Front matter (short)

- **Title**, your name, course, date.
- **Abstract.** We build a **long-only, fully invested CSI500** portfolio from **cross-sectional return forecasts** on weekly-style **5-session** labels, using **engineered technical and index-relative factors** (final panel: **`features_new`**, 43 numeric inputs from constituent OHLCV and the **000905** index). Hyperparameters are chosen with **grid search** rather than purely greedy coordinate-wise tuning, because **one-at-a-time refinement does not reliably reach a strong configuration** when interactions among knobs matter. Model quality is scored with **embargoed time-series cross-validation**, typically **5–8 folds**, reporting **mean validation rank IC** and its **sample standard deviation** to summarize both level and stability; **we occasionally use fewer folds or turn off inner CV** when the extra computation is not justified for a large walk-forward batch. For **out-of-sample stress checks**, we also run **rolling evaluation windows** aligned with the assignment: **three- and five-trading-day** return windows, with **successive evaluation origins stepped by seven trading days** so snapshots do not overlap day-for-day. *[Add one sentence on main test / live excess vs baseline when you freeze numbers.]*

### Timeline

1. **Baselines and XGBoost (late Apr):** Tuned XGBoost with **time-series CV** (often **8** folds; some runs use **5** or **`--cv-folds 0`**). Validation = **10 trading days** + **5-day embargo** vs the 5-session label; roll / backtests often **end in late April 2026** (holdout geometry varies by script).
2. **`features_1` and MLP (late Apr–early May):** First custom factor panel; **`baseline_mlp`** with **grid / sweep** tuning (e.g. `alpha`, hidden layers). **Submission 1:** MLP + **`features_1`**.
3. **More models + Nicholai extended (early May):** **LightGBM**, **Ridge / ElasticNet**, **Random Forest**; **`feature_1_nicholai_extended`** (OHLCV + **000905**-relative fields).
4. **`features_new` and ensembles (mid May onward):** **43** numeric features; **XGB + LGB + RF** ensembles with **uniform z-score**, **simplex** (MSE / IC), **rank-percentile** blends, and portfolio schemes (e.g. **rank_exp**). **Trees** usually beat **MLP** on holdout IC; blends often **drop or down-weight MLP**.

---

## 1. Factors (25% of report) — *what signals and why*

**Implementation (final):** `features_new.py` — **43** numeric inputs at default settings (union of three column groups below), using CSI500 daily OHLCV from `data/prices.parquet` and benchmark levels from `data/index.parquet`. The module **re-exports** the same **`target_5d`** label and **`FORWARD_HORIZON = 5`** as `feature_1_nicholai_extended.py`. For historical comparisons against the pre-`features_new` stack, see `docs/2026-05-10_101731_feature-1-nicholai-extended-models-summary.md` (extended-only experiments).

### 1.1 Problem and prediction target

We solve a **cross-sectional regression** setup: at each decision date \(t\), each stock gets a feature vector built from information available at or before the **official close** on \(t\). The **label** is the **five trading-day forward total return** on the forward-adjusted close:

\[
y_{i,t} = \frac{\text{close}_{i,t+5}}{\text{close}_{i,t}} - 1
\]

In code this is `target_5d` with `FORWARD_HORIZON = 5`. We chose **five sessions** because it matches a **weekly economic horizon** typical for short-term CSI500 rotation and aligns with the course evaluation windows (multi-day holding periods). Models are trained to predict \(y\); portfolio construction uses predicted **level** (higher predicted forward return ⇒ higher score), not a binary label.

**Look-ahead:** Features use only lags, rolling windows ending at \(t\), and same-day OHLC that are known after the close (our training scripts align the training row to date \(t\) and shift the target with `close.shift(-5)`, so no future prices enter the feature block). Rows with missing features or target are dropped in `training_frame` / withheld at prediction in `prediction_frame`.

### 1.2 Relation to the base Nicholai panel

`feature_1_nicholai.py` already combines **medium-horizon momentum** (e.g. 5d–60d returns), **realized volatility**, **liquidity / turnover**, **moving-average distance**, **RSI**, and **short-term reversals** (2d–3d returns, distances to MA5/MA10, a fast MACD ribbon), plus a few **cross-sectional rank** transforms. **`feature_1_nicholai_extended`** keeps that entire core and adds:

- **Intraday / range structure:** close location in the daily range (`clv_1d`), high–low range as a fraction of price (`hl_range_pct`), overnight gap vs prior close, **Parkinson** variance from high/low over 10 days (uses OHLC).
- **Trend / volatility shape:** Bollinger width (`bb_width_20d`), **MACD histogram** (12/26/9 style), **20-day price position** (where close sits between rolling min and max).
- **Liquidity stress:** **Amihud** illiquidity (|return| / traded amount) and its 10-day mean.
- **Benchmark-relative returns:** stock 1d/5d return **minus** CSI500 index return the same day (`ret_1d_ex_idx`, `ret_5d_ex_idx`) so the model sees **active return** components relevant for beating the index over the next week.
- **Risk-adjusted momentum:** `risk_adj_5d` = 5d return divided by 20d volatility—**Sharpe-like** scale that may stabilize the link between past 5d move and the *next* 5d outcome.
- **Extra cross-sectional ranks:** percentile ranks within **date** for additional raw columns (`ret_1d`, `ret_10d`, `rsi_14`, `close_over_ma20`, `volume_z_20d`, `price_position_20d`), which helps tree and linear models compare stocks **within the same day** even when volatility regimes differ.

Compared with the smaller starter **`features.py`** / **`features_1_nicholai`**-style panels documented elsewhere, the extended file trades **complexity and data requirements** (needs **open/high/low** and `index.parquet`) for **richer microstructure and benchmark-relative signal**, which our logged runs (`docs/experiment-runs.csv`, `docs/*-experiment-runs.csv`) show is empirically competitive on validation IC and on held-out-style score rolls for XGBoost, LightGBM, RF, linear, and ensemble recipes.

### 1.3 `features_new.py` — final stacked design

Submissions and the locked tree ensemble use **`features_new`**, not the extended module alone. Pipeline:

1. **`build_features(prices, index_df)`** calls **`feature_1_nicholai_extended.build_features`** (everything in §1.2).
2. **`long_relative` group (2 cols):** merge index **10d** and **20d** simple returns on **`close`**, then  
   **`ret_10d_ex_idx` = `ret_10d` − index 10d return**, **`ret_20d_ex_idx` = `ret_20d` − index 20d return** (same calendar as the stock bar). This **extends** the short-horizon active-return family already inside extended (`ret_1d_ex_idx`, `ret_5d_ex_idx`) to **medium** horizons aligned with momentum windows in the panel.
3. **`risk_shape` group (2 cols), per `stock_code`:**  
   **`dd_20d`** = `close / rolling_max_20(close) − 1` (drawdown vs trailing 20-session high);  
   **`vol_ratio_20_60`** = `std(ret_1d, 20) / (std(ret_1d, 60) + ε)` — **short vs long** realized-vol ratio (vol **term structure**).

**Groups and ablations:** Resolved **`FEATURE_COLUMNS`** = ordered union of selected groups. Defined in code as **`extended`** (all `feature_1_nicholai_extended.FEATURE_COLUMNS`), **`long_relative`**, **`risk_shape`**. Default: **all three** → **43** features. Optional env **before import / subprocess:**  
`FEATURES_NEW_GROUPS=extended,long_relative,risk_shape` (omit a token to drop that group only). Inspect via `python features_new.py --show-columns`.

### 1.4 Signal inventory (why each factor is plausible for **next 5 days**)

Below, “horizon fit” explains why the signal is a reasonable *same-week* predictor—not multi-year alpha.

| Signal(s) | Definition (at close \(t\)) | Rationale for **5-day** horizon |
| --- | --- | --- |
| `ret_1d`, `ret_2d`, `ret_3d`, `ret_5d`, `ret_10d`, `ret_20d`, `ret_60d` | \(k\)-day **simple** returns via `pct_change(k)` on adjusted close | Short lags capture **continuation vs reversal** over the coming week; longer lags add **trend / overextension** context without using future data. |
| `vol_20d` | 20d std of daily returns | High vol warns that raw returns are noisy; pairs with `risk_adj_5d` for **scale-normalized** momentum. |
| `volume_z_20d`, `turnover_ma_20d`, `vol_spike_ratio` | Volume surprise vs 20d stats; average turnover; vol vs 5d mean volume | **Participation** and **attention** often precede continued drift or mean reversion over days (not minutes). |
| `close_over_ma20`, `close_over_ma60`, `dist_from_ma5`, `dist_from_ma10` | Price vs moving averages | **Distance to trend** flags short-term stretch; informative when the target is a full week ahead. |
| `rsi_14` | Classic RSI(14) | **Overbought / oversold** pressure over roughly 3 weeks of closes; can interact with 5d continuation. |
| `macd_10_20`, `macd_hist` | Fast EMA spread; MACD − signal | **Short trend strength** and **acceleration**; responsive enough for weekly bets. |
| `price_position_20d` | Close within 20d high–low range | **Range position** encodes breakout vs congestion before the next week. |
| `bb_width_20d` | Normalized Bollinger band width | **Compression** often precedes volatility expansion over subsequent days. |
| `price_vol_sync` | Indicator: up day & volume up | **Confirmation** of moves by volume; may rank names for near-term follow-through. |
| `clv_1d`, `hl_range_pct` | Close location in range; range / close | **Intraday pressure** (buying/selling into the close) as a **carry** hint for the next sessions. |
| `overnight_gap_1d` | Open vs prior close | **Overnight demand** distinct from intraday drift; literature often treats it as a separate risk component. |
| `parkinson_var_10d` | High-low Parkinson variance estimator | Uses **intraday range** to estimate volatility; can dominate close-to-close vol when gaps matter. |
| `amihud_1d`, `amihud_ma10` | \|ret\| / amount; 10d mean | **Price impact / illiquidity**; may forecast **capacity** and noisier next-week realization. |
| `ret_1d_ex_idx`, `ret_5d_ex_idx` | Stock return minus index return | **Stock-specific** motion vs benchmark directly matches our **excess-return** evaluation over multi-day windows. |
| `ret_10d_ex_idx`, `ret_20d_ex_idx` | Stock **10d / 20d** return minus index **same horizon** return (`features_new`) | Same **active-return** idea at horizons that overlap typical **weekly** positioning; helps trees separate **idiosyncratic** drift from market beta over longer lookbacks than 1d/5d. |
| `dd_20d` | Drawdown vs 20-session high (`features_new`) | **Local** **peak‑anchored** stress; names deep in drawdown vs peers may mean-revert or continue within the **next week** depending on regime. |
| `vol_ratio_20_60` | Short-window vol / long-window vol (`features_new`) | **Regime shift** cue (vol **compressing** vs **elevated**); can interact with momentum and targets a **multi-day** holding window. |
| `risk_adj_5d` | `ret_5d / vol_20d` | Separates **direction** from **recent risk regime**; may improve cross-sectional comparability for a **5d** target. |
| `ret_*_rank`, `vol_20d_rank`, `rsi_14_rank`, `close_over_ma20_rank`, `volume_z_20d_rank`, `price_position_20d_rank` | Cross-sectional percentile rank by date | Forces the model to use **relative** ordering among CSI500 names on \(t\), robust to level shifts in volatility. |

*No fundamentals or alternative text data* are in this module; everything is **tradeable OHLCV + index**, which matches the course data bundle and keeps timestamps easy to audit.

### 1.5 Preprocessing and leakage discipline

- **Panel construction:** Per-stock time series are computed in `groupby("stock_code")` order; index fields are merged **on `date`** from `index.parquet`. In **`features_new`**, index excess features use the same **date-aligned** index close series as the extended module’s **1d/5d** index relatives.
- **Missing data:** Training uses `training_frame`, which **drops rows with NaN in any feature or target** (warm-up periods for rolling windows naturally missing early history).
- **Cross-sectional ranks:** Computed with `groupby("date")...rank(pct=True)` after the panel is stacked—**only peers on the same calendar date** are compared.
- **Scaling:** Tree models consume raw engineered values; **linear / MLP** baselines apply scalers inside their own pipelines (`baseline_ridge`, `baseline_mlp`), not inside this module.
- **Train / validation / test:** Enforced in experiment scripts by **cutting the calendar** (`max_date`, holdout blocks, roll-forward `as-of`). We do **not** shuffle random rows across dates.

We did **not** run automatic correlation-based feature pruning for this report draft: the full **`FEATURE_COLUMNS`** list is used as resolved by **`features_new`** (default groups) so results remain **reproducible** from a single **`--features-module features_new`** (or equivalent import in ensemble code).

### 1.6 Feature selection

**None beyond the default group union:** all **43** columns in **`features_new.FEATURE_COLUMNS`** (default **`FEATURES_NEW_GROUPS`**) are kept so the report, ensemble scripts, and Gradescope CSVs trace to **`features_new.py`**. Finer ablations (dropping **`long_relative`** or **`risk_shape`** only, env-based) can be documented in Analysis if you run them; dropping **`extended`** would remove the Nicholai stack entirely and is not the default.

---

## 2. Models (25% of report) — *how you trained and built the portfolio*

**Factor inputs:** All experiments tied to the **final** submission pipeline should state **`features_new`** (§1.3) so feature count and timing match **`ensemble_locked_xgb_lgb_features_new.py`** / `baseline_ensemble_uniform.py` runs (**43** columns by default).

**Goal:** Someone could **reimplement** your pipeline at a high level.

### 2.1 Data split and evaluation design

- **Training / validation / test** boundaries (calendar dates). Diagram or bullet timeline.
- How you used validation (early stopping, hyperparameter search, model choice).
- **Baseline you must beat** for self-test: name it (e.g. course XGBoost baseline) and same split.

### 2.2 Model family and training

- Algorithm(s): e.g. linear, GBDT, neural net — **why** for tabular, noisy, cross-sectional data.
- Loss/objective (MSE, Huber, ranking loss, etc.) and **why** it matches the task.
- Key hyperparameters (table: name, value, how chosen — grid, random, default).
- Regularization, seeds, software versions if reproducibility matters.

### 2.3 From scores to portfolio weights

- How raw model outputs become **long-only** weights: top-\(k\), softmax over scores, equal-weight within tier, cap at **10%**, min **30** names, renormalization to sum 1.
- Any **risk** or **neutralization** step (sector neutral, beta neutral) — if none, say so.

### 2.4 What you actually submitted

- Which model(s) produced **Submission 1** and **Submission 2** (same vs different).
- Path to code entry point and command to reproduce each CSV (aligns with README reproducibility requirement). **Example (final tree ensemble on `features_new`):** `ensemble_locked_xgb_lgb_features_new.py` with optional `--blend-method` / portfolio flags forwarded from `baseline_ensemble_uniform.py`; then `python validate_submission.py <path>`.

---

## 3. Results (25% of report) — *held-out performance vs baseline*

**Goal:** Honest numbers on **held-out** data; clear comparison to baseline.

### 3.1 Metrics

- Define **primary** test metrics (e.g. rank IC, excess return vs index on held-out weeks, MSE if regression). One short formula if needed.
- Secondary metrics optional (IR, drawdown) — note they are not graded for live eval but show understanding.

### 3.2 Main tables

- **Validation**: summary across folds or rolling windows (mean ± std).
- **Test**: single held-out period performance — **your model vs baseline**, same protocol.
- If you ensembled: ablation (best single model vs ensemble).

### 3.3 Figures (pick 2–4)

- Cumulative portfolio vs benchmark on test (if you simulate weekly weights).
- IC or score distribution across time.
- Feature importance or SHAP summary (one plot).

State **limitations**: one bad window does not invalidate the method if you show variance across splits.

---

## 4. Analysis (25% of report) — *what worked, what failed, why*

**Goal:** Critical thinking, not marketing.

### 4.1 What worked

- 2–4 concrete items tied to **evidence** (e.g. “momentum + turnover interacted; validation IC rose when …”).
- Link to **finance intuition** or **ML intuition** (noise, correlation structure).

### 4.2 What did not work

- Experiments that hurt performance — show **negative results** briefly (table or one paragraph each).
- Possible reasons: overfitting, wrong horizon, normalization leakage you fixed, universe drift.

### 4.3 Robustness and failure modes

- Sensitivity to hyperparameters, random seed, train-window length.
- **Halts, limits, delisting** — how you tried to mitigate (or acknowledge you did not).

---

## 5. Integrity & reproducibility (brief but required)

- **Dependencies**: `requirements.txt` / Python version.
- **Random seeds** and config files.
- **External data** and licenses (if any beyond course snapshot).
- **Generative AI and tooling**: **Cursor Agent** (IDE-embedded assistant) was used for coding help—refactors, debugging, and drafting or editing parts of this report—and **Google Gemini** for brainstorming, explaining finance and ML concepts, and occasional code or prose suggestions. Final modeling choices, runs, figures, and submission outputs were verified locally; no proprietary or undisclosed datasets were introduced via these tools.
- **Acknowledgements**: Tutorials and third-party code as cited in-repo; **informal finance and markets discussion with friends** (consultation only, not joint implementation).

---

## 6. References

- Papers, docs, any non-obvious formulas (IC, Sharpe, etc.).

---

## Checklist before submission

| Rubric block | Self-check |
| --- | --- |
| Factors | Reader knows every major signal group and timing vs target. |
| Models | Splits, training objective, and weight construction are explicit. |
| Results | Held-out **test** numbers vs **baseline**, same evaluation protocol. |
| Analysis | Both successes **and** failures, with plausible mechanisms. |
| Repro | Code paths + commands to regenerate both Gradescope CSVs. |

---

*Draft scaffold — fill in your run outputs from `logs/`, `docs/experiment-runs.csv`, and your ensemble scripts. Final factors: **`features_new`** (`features_new.py`).*
