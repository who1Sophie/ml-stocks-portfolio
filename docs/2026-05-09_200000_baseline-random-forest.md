# Random Forest baseline (`baseline_randomforest.py`)

This note explains what the script does, how the **tuning grid** works, how **time-series CV** scores each trial, and how to read the **console output** and log file.

## Role in the pipeline

- **Learner**: `sklearn.ensemble.RandomForestRegressor` — an ensemble of **bagged** decision trees (bootstrap samples, random feature subsets per split). This is **not** gradient boosting (that is **LightGBM** / **XGBoost** in this repo).
- **Target**: whatever the feature module defines (default stack uses **5-day** forward adjusted return via `FORWARD_HORIZON` in `--features-module`).
- **Objective for tuning**: **cross-sectional rank information coefficient (IC)** — for each validation day with enough names, Spearman correlation between predicted score and realized target; fold IC is the **mean** of those daily ICs over the validation window. The grid picks hyperparameters that maximize **mean fold IC** across CV folds; ties break on **lower** standard deviation of fold ICs (more stable).

## Data geometry vs `--as-of`

1. Build the full feature panel from `data/prices.parquet` (and `data/index.parquet` if the feature module needs it).
2. **Train cutoff**: last date for supervised rows is **`as_of` minus `FORWARD_HORIZON` trading sessions** on the stock calendar (same rule as other baselines).
3. **`train_pool`**: all supervised rows with `date ≤ train_cutoff`.
4. **Final submission model** is always **refit on the entire `train_pool`** after tuning, then scores names on **`--as-of`** via `prediction_frame`.

## Time-series CV (`--cv-folds`, default **8**)

CV uses **non-overlapping validation blocks** at the **end** of the `train_pool` date index, separated by an **embargo** so training does not end the day before validation starts.

- **`VAL_DAYS`** (default **10**): length of each validation block in **trading days**.
- **`EMBARGO_DAYS`** (default **5**): trading days **discarded** between the end of training for that fold and the start of that fold’s validation window.
- Fold **0** (printed as fold **1**) is the **most recent** validation window.

Each trial **retrains a fresh RF** on that fold’s training slice only, predicts on the fold’s validation slice, and computes **one rank IC scalar** per fold. With **K** folds you get **K** numbers; the trial reports:

- **CV mean IC** = mean of those K values (NaN folds omitted from the mean if any).
- **CV std** = sample standard deviation (ddof=1) of the non-NaN fold ICs (`std = 0` if only one valid fold).

**History requirement**: you need enough trading days in `train_pool` for K folds, or the script raises with a minimum day count (same idea as `baseline_lightgbm.py`).

Override geometry with **`--val-days`** and **`--embargo-days`** if you align experiments across models.

### `--cv-folds 0` (single holdout)

No folding. One **tail holdout**: training rows end **before** the last `val_days + embargo_days` block; validation is the last **`val_days`** sessions. Selection uses **one** holdout rank IC (std treated as 0 for ranking). Faster, more like early `baseline_xgboost` usage.

## Tuning grid (Cartesian product)

Three axes, each a **comma-separated** list. The script takes the **Cartesian product** — every combination is one **trial**.

| Flag | Meaning |
|------|--------|
| `--n-estimators` | Number of trees in the forest (more trees → lower variance of the ensemble, slower). |
| `--max-depth` | Maximum depth of each tree. Use **`none`** (or `-1` in code path) for **unlimited** depth. |
| `--min-samples-leaf` | Minimum rows in a leaf; **larger** values → **shallower / smoother** fits, less overfit. |

**Default grids** (when you omit these flags entirely):

- `n_estimators`: `300,450,600,800,1000` → **5** values  
- `max_depth`: `8,12,16,24,none` → **5** values  
- `min_samples_leaf`: `8,20,50,120` → **4** values  

**Total default trials = 5 × 5 × 4 = 100.** That can take a long time; narrow the lists for development.

Other important flags (not expanded in a multi-axis grid — one value per run unless you run multiple commands):

- `--max-features` (default `sqrt`): how many features are eligible per split (`sqrt`, `log2`, or a numeric fraction/count).
- `--max-samples` (default `0.8`): fraction of rows sampled per tree when `bootstrap=True`.
- `--min-samples-split`: minimum samples to split an internal node (default 2).
- `--random-state`: RNG seed for reproducibility of the forest.

## Portfolio output

After choosing the best trial, the script **refits** on **full `train_pool`**, predicts scores on `--as-of`, then builds weights: **top `--top-k` names** by score, **rank-weighted**, then **iterative 10% cap** and full investment (`--top-k` default 50; competition requires at least 30 names with positive weight).

Output: CSV with `stock_code,weight`.

## Log file

Stdout is **tee’d** to:

`logs/rf_train/<YYYYMMDD_HHMMSS>.log`

Use it to recover full grids and IC lines after a long run.

## How to read the console output (typical `--cv-folds 8`)

1. **`>> Features module:`** — which `--features-module` and how many columns.
2. **`>> Hyperparameter grid: N trials`** — Cartesian product size.
3. **`>> Time-series CV: K folds | val_days=… embargo_days=…`**
4. Per **trial**:
   - Identifier line: `n_estimators`, `max_depth`, `min_samples_leaf`.
   - **`CV mean IC` / `CV std`** — selection metrics for that trial.
   - With **`--verbose-folds`**: every fold’s IC (very long for 100 trials × 8 folds).
5. **`>> Best configuration`** — dict of winning hyperparameters.
6. **`CV mean IC` / `CV std`** for the winner — repeats the best trial’s aggregate.
7. **`fold i/K: rank IC = …`** — per-fold ICs **only for the winning trial** (unless verbose printed all folds).
8. **`>> Refitting on full train_pool`** then **`>> Wrote … names`** and weight min/max/sum.

## Example commands

```bash
# Full default grid + 8-fold CV (slow)
python baseline_randomforest.py --features-module features_1 --out submissions/rf.csv

# Small grid, 8-fold CV
python baseline_randomforest.py --features-module features_orig \
  --n-estimators 400,600 --max-depth 12,20,none --min-samples-leaf 20,40

# Quick smoke: 2 folds, single-ish grid
python baseline_randomforest.py --cv-folds 2 --n-estimators 200 --max-depth 10 --min-samples-leaf 30

# No CV — one holdout only
python baseline_randomforest.py --cv-folds 0

python validate_submission.py submissions/rf.csv
```

## Mental model: RF vs GBDT in this repo

| | Random Forest | LightGBM / XGBoost |
|---|----------------|---------------------|
| Ensemble | Many trees on **bootstrapped** rows, **average** predictions | Trees added **sequentially** to reduce loss (boosting) |
| Tuning feel | Often needs tuning **`max_depth`**, **`min_samples_leaf`**, **`n_estimators`** | Often **`learning_rate`**, **`num_leaves`/`max_depth`**, **`n_estimators`** |

Same **IC** and **portfolio** conventions; only the learner and grid differ.

---

*Source: `baseline_randomforest.py` in the repo root.*
