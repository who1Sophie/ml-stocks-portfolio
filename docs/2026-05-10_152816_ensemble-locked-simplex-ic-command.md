# Command: locked **xgb + lgb + rf** on **`features_new`** with **`simplex_ic`** blend

**Author capture:** `2026-05-10 15:28:16` local wall time (filename stamp `2026-05-10_152816`).

## Command

```bash
python ensemble_locked_xgb_lgb_features_new.py \
  --blend-method simplex_ic \
  --as-of 20260430 \
  --out submissions/3ic.csv
```

**Note:** The original string ended in `submissions/3ic.cs` — that extension is almost certainly a typo; competition submissions must be UTF‑8 CSV with header `stock_code,weight`. Use `.csv` (as above) for Gradescope.

## What this runs

1. **`ensemble_locked_xgb_lgb_features_new.py`** is a thin wrapper: it builds a long default argv from **`locked_argv()`** (models, tree hyperparameters, feature modules, default `--blend-method uniform`, default portfolio scheme, etc.), then appends anything you pass on the CLI (`sys.argv`). The merged list is parsed by **`baseline_ensemble_uniform.build_parser()`** and executed via **`run_ensemble`**.

2. **`--blend-method simplex_ic`** (Method 3b in `baseline_ensemble_uniform`) **overrides** the wrapper’s embedded default **`uniform`**. On the **validation / holdout** slice (same embargoed tail geometry as other single-window `cv_folds=0` ensemble runs), the code:
   - cross-sectionally **z-scores** each member model’s predictions **per date** (same geometry as the `uniform` blend);
   - finds **nonnegative weights that sum to 1** on the **probability simplex** to **maximize mean validation Spearman rank IC** of the **weighted z-scored** blend vs the forward target;
   - prints the fitted weights; then **refits** members on the usual train pool and applies those weights to **z-scored** test-as-of scores when forming the blended score for **`build_portfolio`**.

   Contrast: **`simplex_mse`** fits weights to minimize MSE on **raw** preds and blends **raw** preds at prediction time; **`simplex_ic`** is IC-oriented and blends in **z-score space**.

3. **`--as-of 20260430`** — prediction / portfolio date is aligned to the trading calendar in the feature panel; supervised rows use **`date ≤`** the train cutoff defined by **`as_of` minus `FORWARD_HORIZON`** stock sessions. For **`features_new`**, **`FORWARD_HORIZON` is 5** (inherited from `feature_1_nicholai_extended`).

4. **`--out submissions/3ic.csv`** — writes a **long-only** portfolio CSV (**≥30** names, **≤10%** per line, weights sum **1.0 ± 1e-4**) under the repo’s submission rules. Validate before upload:  
   `python validate_submission.py submissions/3ic.csv`.

## Implicit settings (not on the command line)

From **`ensemble_locked_xgb_lgb_features_new.py`** unless overridden by further flags:

| Item | Typical locked value |
|------|----------------------|
| Models | **`xgb,lgb,rf`** (all three use **`features_new`**) |
| CV / validation | **`--cv-folds 0`** (single tail holdout; not full multi-fold CV) |
| Top‑K | **30** names |
| Default blend in file | `uniform` — **replaced here** by `simplex_ic` |
| Portfolio weights | **`rank_squared`** and temperature **4.0** from constants (override with `--portfolio-weight-scheme`, `--portfolio-exp-temperature` if needed) |
| Paths | Reads **`data/prices.parquet`**, **`data/index.parquet`** (and `data/constituents.csv` via ensemble pipeline) |

Optional environment: **`FEATURES_NEW_GROUPS`** controls which column groups **`features_new`** exposes (default is extended + long_relative + risk_shape). Set before launch if you ablated groups.

## Outputs

- **`submissions/3ic.csv`** — submission weights for **`--as-of 20260430`**.
- Console: per-member validation metrics, **`simplex_ic`** holdout line with learned **weights**, blend rank IC, and portfolio construction messages from **`build_portfolio`**.

## Related code

- `baseline_ensemble_uniform.py` — blend methods, **`_simplex_weights_ic`**, **`build_portfolio`**
- `ensemble_locked_xgb_lgb_features_new.py` — **`locked_argv()`** + **`parse_args(locked_argv() + sys.argv[1:])`**

---

*End of note.*
