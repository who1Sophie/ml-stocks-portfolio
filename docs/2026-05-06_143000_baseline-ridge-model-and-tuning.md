# `baseline_ridge.py`: model overview and tuning ranges

This note describes the **linear baseline** script, what it optimizes, and **practical search ranges** for CLI flags. It reflects the implementation as of its pairing with **`features_1.py`** (no index features, no feature presets).

---

## 1. What problem it solves

The competition asks for a **long-only portfolio** over the CSI500 universe. This script:

1. Builds a panel of **tabular features** and a **5-trading-day forward return** target from `data/prices.parquet` via **`features_1.build_features`**.
2. Splits history into **train** and **validation** with an **embargo** gap (no training rows from dates that are too close to validation labels), reducing look-ahead leakage.
3. Fits a **scaled linear model** (scikit-learn `Pipeline`: scaler → linear estimator).
4. Chooses hyperparameters by **maximizing the mean daily rank IC** on validation, with **ties broken by lower standard deviation** of those daily ICs.
5. Scores stocks on the prediction date (`--as-of` or latest bar), takes **top `--top-k`** by score, and maps scores to **weights** with a **10% per-name cap** and weights summing to 1.

**Rank IC (information coefficient):** for each validation day, Spearman correlation between predicted score and realized **5d forward return** across stocks (days with fewer than 20 names skipped). The tuning objective is the **mean** of those daily ICs; **std** is the sample standard deviation (`ddof=1`) across days with at least one valid IC.

---

## 2. Features and target (from `features_1`)

- **Target:** `target_5d` = close(t+5)/close(t) − 1 on **forward-adjusted** close (defined in `features_1`; do not change for alignment with the task).
- **Features:** `FEATURE_COLUMNS` in `features_1.py` — returns at multiple horizons, volatility, volume z-scores, moving-average distances, RSI, short-term momentum/mean-reversion style fields, volume spike ratio, and **cross-sectional rank** transforms of selected raw features per day.

Training rows require **non-NaN** features and target; prediction rows require **non-NaN** features only.

---

## 3. The fitted model (inside the `Pipeline`)

### Step A: scaling

| `--scaler` | Role |
|------------|------|
| `standard` | `StandardScaler` — zero mean, unit variance **per feature** on the training set. |
| `robust` | `RobustScaler` — centers/scales using median and IQR, **less sensitive to outliers** (often reasonable for equity panels). |

Same scaler is **fit on train** and applied to validation and the final prediction frame.

### Step B: linear estimator (`--estimator`)

| Value | Class | Idea |
|-------|--------|------|
| `ridge` | `Ridge` | L2 shrinkage; **alpha** controls strength (larger → simpler, smaller coefficients). Stable default for many correlated technicals. |
| `elasticnet` | `ElasticNet` | **L1 + L2**; **`l1_ratio`** mixes Lasso (1) vs Ridge (0). Can zero some coefficients when signals are weak or redundant. |
| `huber` | `HuberRegressor` | **Robust** to **outliers in the target** (occasional huge 5d moves); **`epsilon`** sets transition between quadratic and linear loss. Still linear in features after scaling. |

All use **`fit_intercept=True`**.

### Optional: recency weights (`--recency-half-life`)

If set to a **positive** value (in **trading days**), each training row gets a weight \(0.5^{\,\text{lag}/h}\) where **lag** is how many trading days older the row is than the most recent training day. **Newer** data counts more. If `0` (default), all training rows have equal weight.

---

## 4. Train / validation geometry (tunable)

Defaults in code: **`VAL_DAYS = 10`**, **`EMBARGO_DAYS = 5`**, **`FORWARD_HORIZON = 5`** (from `features_1`).

- **`--val-days`:** length of the **trailing validation** calendar in the training pool (trading days).
- **`--embargo-days`:** **gap** between the last training date and the first validation date (trading days). Helps separate training labels from validation periods given the **5d** label horizon.

**Suggested ranges to try:**

| Flag | Default | Reasonable search |
|------|---------|-------------------|
| `--val-days` | 10 | **5–60** trading days. Shorter → noisier IC; longer → more stable but older regime mix. |
| `--embargo-days` | 5 | **0–15**. **At least** the forward horizon (5) is a sensible minimum to avoid obvious overlap of information; **5–10** is a conservative starting band. |

---

## 5. Hyperparameter ranges for tuning

Below: **script defaults** and **ranges** that are usually informative without exploding runtime (the script **grid-searches** Cartesian products for ElasticNet and Huber).

### `alpha` (`--alphas`)

Comma-separated list; script picks the best **(mean IC, then min std)** among listed values.

| Estimator | Default grid (if `--alphas` omitted) | Suggested manual ranges |
|-----------|--------------------------------------|-------------------------|
| **ridge** | `np.logspace(-3, 4, 16)` → about `1e-3` … `1e4` | Coarse: **`1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100`**. Finer around the best decade. Very large alpha → near-zero weights. |
| **elasticnet** | Same as ridge if omitted | Often **`1e-4`–`1`** for `alpha` when features are standardized; if too sparse, **decrease** alpha; if overfit/noisy val IC, **increase**. |
| **huber** | `np.logspace(-4, 0, 9)` → **`1e-4` … `1`** | Same band is reasonable; Huber’s **alpha** is an L2-style penalty on coefficients in sklearn. |

**Practical tips**

- If validation IC is **flat** vs alpha, your bottleneck may be **features** or **val window noise**, not regularization.
- If the **best alpha** hits the **minimum** of your grid, extend **lower**; if it hits the **maximum**, extend **higher**.

### ElasticNet: `l1_ratio` (`--l1-ratios`)

Only used when `--estimator elasticnet`. Default single value **`0.5`** if you pass one.

**Suggested grid:** **`0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0`**

- Near **0** → behaves like Ridge.
- Near **1** → more Lasso (sparser).

Pair with a **moderate** `alpha` grid first, then refine.

### Huber: `epsilon` (`--huber-epsilon`)

Only for `--estimator huber`. Default **`1.35`**. sklearn default is **1.35**; smaller **epsilon** → more robust (more linear loss), larger → closer to OLS behavior.

**Suggested grid:** **`1.25, 1.35, 1.5, 1.75, 2.0`**

If training **does not converge** (rare at `max_iter=200`), try slightly **larger** epsilon or increase `max_iter` in code.

### Scaler (`--scaler`)

Only two choices: **`standard`** vs **`robust`**.

- Try **`robust`** when tails/outliers dominate scaled features.
- If results are similar, **`standard`** is a fine default.

### Recency (`--recency-half-life`)

**Suggested trials:** **`0`** (off), **`20`**, **`60`**, **`126`** (~half a trading year), **`252`**

- Too **small** → almost only last few days matter (high variance).
- Too **large** → close to uniform weights.

---

## 6. Portfolio knobs

| Flag | Notes |
|------|--------|
| `--top-k` | Default **50**; competition requires **≥30** names with positive weight. |
| `--as-of` | `YYYYMMDD` scoring date; must have a row in the built panel after `dropna` on features. |

---

## 7. Example commands

```bash
# Wide Ridge sweep (coarse)
python baseline_ridge.py --estimator ridge --scaler robust \
  --alphas 0.0001,0.001,0.01,0.1,1,10,100,1000 --out submission_ridge.csv

# ElasticNet: alpha × l1_ratio grid
python baseline_ridge.py --estimator elasticnet --scaler robust \
  --alphas 0.001,0.01,0.1,1 --l1-ratios 0.2,0.5,0.8 --recency-half-life 60 \
  --out submission_en.csv

# Huber: alpha × epsilon
python baseline_ridge.py --estimator huber --scaler robust \
  --alphas 0.0001,0.001,0.01,0.1,1 --huber-epsilon 1.25,1.35,1.5 \
  --out submission_huber.csv
```

---

## 8. Caveats

- **Validation rank IC is noisy**; small differences are rarely statistically decisive on one window. Prefer **multiple windows / walk-forward** for serious model comparison (see project `MEMORY.md`).
- The script **does not** use benchmark/index bars; **`features_1`** is price-volume technicals only. Excess return vs CSI500 is evaluated **after** submission, not inside this objective.
- Grid size: ElasticNet is **len(alphas) × len(l1_ratios)** fits; Huber is **len(alphas) × len(epsilon)**. Keep grids modest while exploring.

---

*Generated to document `baseline_ridge.py` behavior and tuning guidance; align any “magic numbers” with the current script if it changes.*
