# MLP baseline: how it is built and how it was improved

**Artifact:** `baseline_mlp.py`  
**Context:** CSI500 spring 2026 competition — long-only portfolio from predicted short-horizon returns, same feature panel as `baseline_xgboost.py`.  
**Rationale:** The methods note in `docs/2026-04-23_100000_ml-methods-stock-market.md` suggests a small **DNN / MLP on tabular factors** as a second step after strong tree baselines; this script is that experiment without adding PyTorch.

---

## 1. What the model is

- **Inputs:** The columns in `features.py` (`FEATURE_COLUMNS`): past returns, volatility, volume / turnover behavior, moving-average ratios, RSI, plus cross-sectional ranks of a few signals. All are **per date, per stock** rows in a panel built from `data/prices.parquet`.
- **Target:** `target_5d` — five **trading-day** forward return on the forward-adjusted close (aligned so labels do not leak future closes into features).
- **Predictor:** `sklearn.neural_network.MLPRegressor` (Adam, ReLU), preceded by **scaling** in a `Pipeline` (`StandardScaler` by default).
- **Output use:** Predicted scores rank stocks; the top `top_k` names get **rank-decay weights** with iterative **10% caps** and full investment (`build_portfolio`), matching the XGBoost baseline’s portfolio rule.

So the MLP is a **cross-sectional return regressor** on engineered factors, not a sequence model over raw prices.

---

## 2. Training layout (time-aware, same spirit as the tree baseline)

Constants mirror `baseline_xgboost.py`:

| Idea | Setting |
|------|---------|
| Validation window | Last `VAL_DAYS = 10` trading days in the train pool |
| Embargo | `EMBARGO_DAYS = 5` trading days **dropped** between train and validation so labels do not bleed across the gap |
| Prediction cutoff | Features are only used through `as_of` minus `FORWARD_HORIZON` when building the supervised pool so the latest dates remain usable for inference |

**Train pool:** `training_frame(panel, max_date=train_cutoff)` drops rows with missing features or missing targets (last few days have no 5-day future close).

**Tuning metric:** For each candidate regularization strength `alpha`, the model is fit **only on training rows** (never on validation). On validation, we compute **mean Spearman rank correlation** between predictions and `target_5d` **within each date** (days with fewer than 20 names skipped), then average across days — call this **mean validation rank IC**. That aligns hyperparameter choice with **ranking** quality, which is what the portfolio construction cares about, rather than raw MSE alone.

---

## 3. How the MLP was improved (design iterations)

### 3.1 Speed and scale (sklearn MLP on ~100k+ rows)

`MLPRegressor` on a full multi-year panel is **CPU-heavy**: many rows × many Adam steps per epoch. Early versions tried large alpha grids and sklearn’s **internal** early stopping (`validation_fraction`), which adds extra work each epoch on large data.

**Improvements:**

- **`--max-train-days` (default 504):** Restrict the **hyperparameter sweep** to the **most recent N trading days** of the pre-embargo train window. Fewer rows makes the sweep affordable while still reflecting recent market regimes. Set **`0`** to use **all** training days for the sweep (slower).
- **Larger default `--batch-size` (16384):** Fewer weight updates per epoch on CPU, which often improves wall-clock time at a fixed `max_iter`.
- **Optional `--early-stopping`:** Off by default; turning it on re-enables sklearn’s hold-out monitoring inside the training matrix (useful sometimes, costly on big panels).

### 3.2 Proper “tune on subset, deploy on full train”

A common mistake is to **only** fit on the recent subset and submit: you get fast tuning but leave data on the table.

**Improvement:**

- **`--refit-full` (default on):** After selecting the best `alpha` using the tuning window, **refit once** on the **entire** pre-embargo training set (`date <= train_end`) with that `alpha`, then predict for submission. If the tuning window already equals the full train window, the script **reuses** the best model from the sweep (via a **deep copy** of the fitted pipeline) to avoid an unnecessary second full fit.

`--no-refit-full` keeps the model trained only on the tuning slice (mostly for debugging or ablations).

### 3.3 Regularization grid and architecture

- Default **`alpha` grid:** `{1e-5, 3e-5, 1e-4, 3e-4, 1e-3}` — L2 for MLP; best point chosen by validation mean rank IC.
- Default **hidden layers:** `(128, 64)` — small enough to limit overfitting and runtime; override with `--hidden` (e.g. `256,128`).

### 3.4 Scaling for heavy-tailed factors

Returns and volume-derived features can be **heavy-tailed**. Z-scoring with `StandardScaler` is the default; **`--scaler robust`** switches to `RobustScaler` with quantile range **(5%, 95%)**, which down-weights extreme tails when mapping inputs to a stable scale for the MLP.

### 3.5 Observability and hygiene

- **Per-alpha logging:** Each sweep line prints `alpha`, validation mean rank IC, and `n_iter_` (with stdout flushing) so runs are diagnosable on long jobs.
- **`ConvergenceWarning`:** Filtered during fits to reduce noise; non-convergence still shows up in `n_iter_` hitting `max_iter`.
- **Final diagnostics:** Prints final `n_iter_` and, when available, `loss_curve_` length and terminal loss.
- **Line-buffered stdout** where supported so logs appear promptly in terminals and capture files.

---

## 4. End-to-end flow (summary)

1. Load prices → `build_features` → supervised panel with `FEATURE_COLUMNS` and `target_5d`.
2. Split **train / embargo / val** at the end of the train pool (same embargo idea as the XGBoost script).
3. Optionally restrict **tuning** rows to the last `--max-train-days` sessions.
4. **Sweep `alpha`:** fit pipeline on tuning train, score on val with **mean rank IC**, keep best `alpha` and a **deep copy** of that fitted pipeline.
5. **Deploy model:** If `refit-full` and tuning used a strict subset → **one final fit** on all `train_df_full` with best `alpha`. Else reuse the sweep’s best pipeline.
6. **Predict** on `prediction_frame` for `as_of` → **portfolio** CSV.

---

## 5. Quick usage (copy-paste)

```bash
# Defaults: 504-day sweep, refit on full train, five alphas
python baseline_mlp.py --out submissions/mlp_week1.csv

# Full-history sweep (slow) + robust scaling
python baseline_mlp.py --max-train-days 0 --scaler robust --out submissions/mlp_full.csv

python validate_submission.py submissions/mlp_week1.csv
```

---

## 6. Smoke check (local)

A short run was executed with a **narrow** tuning window, **one** `alpha`, and **low** `max_iter` to verify the pipeline and submission rules; **`validate_submission.py` passed** on the produced CSV. That configuration is for **sanity only**, not a recommended production hyperparameter setting.

---

## 7. Limitations and natural next steps

- **sklearn MLP** is fine for a course baseline but is rarely the fastest or strongest tabular model vs tuned GBDTs; treat this as a **methodology / ablation** branch.
- **No cross-sectional demeaning** of targets inside the net (the model learns level); industry-neutral heads or explicit rank / quantile losses would be separate projects (often needing custom code).
- For **much larger** networks or GPU training, a **PyTorch** rewrite would be the next step; competition rules still require training from scratch and no pretrained “foundation” models.

---

*Write-up generated for the repository experiment log. Filename uses wall-clock time `2026-04-27 14:00:35` local to the machine that created this file.*
