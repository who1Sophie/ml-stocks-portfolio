# XGBoost tuning notes (CSI500 baseline context)

**Wall-clock reference for this filename:** 2026-04-26 15:30:40 CST (China Standard Time, UTC+8).

This note summarizes suggested hyperparameters and pitfalls for tuning the competition **XGBoost regressor** that predicts the **5-day forward return**, with the same **time-based split** and **embargo** pattern as `baseline_xgboost.py`.

## Hyperparameters worth tuning first

The baseline already sets sensible defaults. Prioritize these (ranges are starting grids, not guarantees).

| Knob | Why it matters | Typical direction / range |
| --- | --- | --- |
| `learning_rate` × `n_estimators` | Main bias–variance tradeoff with **early stopping** | Try `0.02–0.1`; allow enough trees (e.g. 600–1200) and let early stopping choose the round (`early_stopping_rounds` often ~20–50). Lower learning rate usually needs more trees. |
| `max_depth` | Interaction complexity; easy to overfit cross-sections | `3–8` (depth `5` is mid; shallower trees often generalize better on noisy equity panels). |
| `min_child_weight` | Leaf size / smoothing | `1–30` (baseline uses `10`; lower if underfitting, higher if overfitting). |
| `subsample` | Row subsampling | `0.6–1.0` (baseline `0.8`). |
| `colsample_bytree` | Feature subsampling | `0.6–1.0` (baseline `0.8`). |
| `reg_lambda` (L2) | Shrinkage / stability | `0.5–5`. Sometimes add small `reg_alpha` (L1) in `0–1`—usually secondary. |
| `gamma` (min split gain) | Extra pruning | `0–0.5` in small steps; can stabilize. |

**Second tier** (often lower ROI): `max_delta_step`, `grow_policy` (`lossguide` vs `depthwise`), etc.

## What to watch out for

1. **Single validation windows are noisy** (`MEMORY.md`, README): one rank IC can mis-rank configs. Prefer **rolling or walk-forward CV** over several periods, then report performance on a **held-out test** after choices are frozen.

2. **Leakage**: Keep the **5-day target**, **`--as-of` cutoff**, and **embargo** consistent with the baseline when tuning; do not let training labels overlap validation feature dates.

3. **Early stopping + hyperparameter selection**: Using the same fold for **early stopping** and **choosing hyperparameters** is slightly optimistic. Safer: **nested** splits, or **multiple rolling folds** each with its own early-stopping validation slice.

4. **Training objective vs grading metric**: The model optimizes **regression loss** on forward returns; grading cares about **portfolio excess return** / rankings. Use `score_submission.py` on historical windows only as a **sanity check**, not as something to grid-search aggressively (overfitting risk).

5. **Reproducibility**: Set `random_state` on `XGBRegressor` (and log seeds in `docs/experiment-runs.csv` and the report). Staff must reproduce submitted portfolios.

6. **Realized P&L vs scores**: Large weights on **illiquid or halted** names can distort realized outcomes; README flags halts and limit locks—watch scorer notes when backtesting.

## Practical recipe

- Run a small **random or grid search** over `(learning_rate, max_depth, min_child_weight, subsample, colsample_bytree, reg_lambda)` with **fixed early stopping**.
- Score each config by **mean validation rank IC across several time splits**, not one slice.
- Pick a winner; run a **final evaluation on a test period** that was not used for any tuning decision.

---

*Aligned with repository `MEMORY.md` and `baseline_xgboost.py` patterns.*
