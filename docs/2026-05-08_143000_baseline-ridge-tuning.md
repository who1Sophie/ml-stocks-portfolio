# Ridge / linear baseline — tuning (`baseline_ridge.py`)

Regularized linear baselines (**Ridge**, **ElasticNet**, **Huber**) on **`features_1` only**. There is **no separate tuner script**; hyperparameters are selected inside `baseline_ridge.py` by maximizing **validation mean rank IC**, with ties broken by **lower** sample std of **daily** ICs over the validation window.

## How selection works

- **Training pool**: supervised rows through `training_frame(..., max_date=train_cutoff)` with cutoff aligned to `--as-of` and `FORWARD_HORIZON` (same embargo idea as tree baselines).
- **Splits**:
  - **`train_df`**: dates **≤ train_end**
  - **Embargo**: **`embargo_days`** (default **5**) trading sessions after `train_end` before validation
  - **`val_df`**: last **`val_days`** (default **10**) trading days in the train pool

Each (`alpha`, and for ElasticNet `l1_ratio`, for Huber `epsilon`) is fitted; the combo with best val IC wins, then the model refits that winner for prediction on `--as-of`.

## Commands

Default Ridge run (built-in α grid — 16 points, `np.logspace(-3, 4, 16)`):

```bash
python baseline_ridge.py --out submissions/ridge_default.csv
```

Custom α grid (primary tuning knob for Ridge):

```bash
python baseline_ridge.py --alphas 0.0001,0.001,0.01,0.1,1,10,100,1000 --out submissions/ridge_tune.csv
```

Coarser hand log grid plus robust scaling:

```bash
python baseline_ridge.py --alphas 1e-4,3e-4,0.001,0.003,0.01,0.03,0.1,0.3,1,3,10,30,100,300,1000,3000 --scaler robust
```

Fix as-of date and portfolio size:

```bash
python baseline_ridge.py --as-of 20260503 --top-k 50 --out submissions/ridge_week1.csv
```

Recency weighting on training rows (half-life in **trading days**):

```bash
python baseline_ridge.py --recency-half-life 60 --alphas 0.001,0.01,0.1,1
```

ElasticNet (Cartesian grid over α × `l1_ratio`):

```bash
python baseline_ridge.py --estimator elasticnet --alphas 0.0001,0.001,0.01 --l1-ratios 0.2,0.5,0.8 --scaler robust
```

Huber — if `--alphas` omitted, defaults to `logspace(-4, 0, 9)`:

```bash
python baseline_ridge.py --estimator huber --alphas 0.001,0.01,0.1 --huber-epsilon 1.35,1.5
```

Longer validation / same embargo:

```bash
python baseline_ridge.py --val-days 20 --embargo-days 5
```

CLI reference:

```bash
python baseline_ridge.py --help
```

Always validate submissions:

```bash
python validate_submission.py submissions/ridge_tune.csv
```

## Parameter ranges to try

| Flag | Role | Suggested exploration |
|------|------|-------------------------|
| `--alphas` | Regularization strength | Default grid is broad (`1e-3` … `1e4`). For manual grids use **log-spaced** steps (~1.5×–3×). **Refine tightly** around the IC peak once you see `best params` printed. |
| `--scaler` | Feature scaling | Compare **`standard`** vs **`robust`**; robust helps heavy-tailed panel features. |
| `--recency-half-life` | Sample weights (`>0`) | Try **disabled (0)** first; then **`30`, `60`, `120`** trading-day half-life if nonstationarity is a concern. |
| `--val-days` | Val window length | Default **10** matches other baselines; **15–20** can stabilize IC estimates at some cost to training length. |
| `--embargo-days` | Train/val gap | Default **5**; change only if you align with another experiment design. |

`--estimator ridge` is the default. ElasticNet adds `--l1-ratios` (comma list; ignored for ridge/huber). Huber adds `--huber-epsilon`.

## Limitations / notes

- **Features**: script is wired to **`features_1`** only (see imports in `baseline_ridge.py`); swapping modules requires code changes.
- **Single tail validation block**: unlike full walk-forward roll scripts, this is one held-out tail window; for stability, compare winners across different `--as-of` dates or log results in `docs/experiment-runs.csv` / a dedicated CSV.

## Source

Summarizes `baseline_ridge.py` behavior and typical CLI usage for the CSI500 competition repo.
