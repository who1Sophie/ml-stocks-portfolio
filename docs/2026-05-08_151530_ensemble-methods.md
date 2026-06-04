# Ensemble methods — step-by-step (CSI500 competition)

**Written:** 2026-05-08  
**Goal:** Combine multiple trained models (e.g. XGBoost, LightGBM, MLP, Ridge) without look-ahead leakage, then turn blended scores into a valid **long-only** submission.

---

## Before you start (all methods)

1. **Pick a time split** that matches your self-test or walk-forward setup (same as single-model runs). Do not mix future information into past training.
2. For every ensemble below, you need **predictions on validation or “pseudo-OOS” rows** that were **not** used to fit that base model’s hyperparameters in a leaky way. The standard pattern is:
   - **Out-of-fold (OOF)** predictions from K rolling train/val folds, **or**
   - A **final hold-out window** that never appears in any tuning objective.
3. **Collect a table** with one row per `(date, stock)` (or whatever grain your scripts use), columns:
   - `y` = your regression/ranking target (if you use it for weight fitting),
   - `pred_xgb`, `pred_lgb`, `pred_mlp`, `pred_ridge`, … = **OOF or hold-out** predictions only.
4. After blending, map blended scores → **weights**: same projection you use now (e.g. cap 10%, min 30 names, sum 1). Run `python validate_submission.py <file>` before any upload.

If a method says “fit weights on validation,” those predictions must be **strictly** from the same no-leakage regime as your report’s validation.

---

## Method 1 — Uniform blend (simplest baseline)

**Idea:** Average standardized predictions so no single model dominates the scale.

### Steps

1. Build the OOF/hold-out prediction table (see “Before you start”).
2. **Optional but recommended:** Within each date, convert each model’s predictions to **cross-sectional z-scores** (mean 0, std 1 per date). Name them `z_xgb`, `z_lgb`, etc.
3. Define  
   `blend = (z_xgb + z_lgb + z_mlp + …) / n`  
   using only models you include (`n` = count).
4. Turn `blend` into portfolio weights with your existing **long-only** construction + constraints.
5. **Optional check:** Compare validation metric (e.g. rank IC, or your walk-forward score) vs best single model on the **same** splits.

**When to use:** First ensemble to implement; establishes whether diversity helps at all.

---

## Method 2 — Fixed non-uniform weights (manual)

**Idea:** Give more weight to stronger models without optimization.

### Steps

1. Same OOF/hold-out table; z-score per model per date (same as Method 1).
2. Choose nonnegative weights `w_xgb`, `w_lgb`, … that sum to 1 (e.g. 0.5 XGB, 0.3 LGB, 0.2 MLP from your judgment after single-model CV).
3.  
   `blend = w_xgb * z_xgb + w_lgb * z_lgb + …`
4. Weights → portfolio; validate submission file.

**When to use:** Quick iteration when one model is clearly best but others add stability.

---

## Method 3 — Validation-optimized convex blend (recommended)

**Idea:** Learn nonnegative blend weights on a **single** validation objective (e.g. minimize MSE of `blend` vs `y`, or maximize average rank IC).

### Steps

1. Build OOF preds: matrix `P` of shape `(N, M)` for `N` rows, `M` models; target vector `y` length `N` **for validation rows only**.
2. **Option A — least squares with simplex:** Find `w >= 0`, `sum(w)=1` minimizing `||P @ w - y||^2`.  
   Implement with scipy (e.g. `scipy.optimize.minimize` with constraints) or a small quadratic program.
3. **Option B — rank IC:** Grid search or Nelder–Mead on the simplex to maximize mean spearman(`blend`, `y`) across dates (define precisely in code).
4. **Critical:** If you also tune these `w` many times while peeking at test, you overfit. Prefer **one** validation period or nested CV for weight selection.
5. **Lock** `w`; on full training data, produce **in-sample** preds for train period if needed, but **final submission** uses models retrained on all allowed history and `blend` with **fixed** `w`.
6. Map final blended scores → portfolio; validate.

**When to use:** Strong default after uniform blend; usually beats hand weights with less guesswork.

---

## Method 4 — Stacking with a simple meta-model

**Idea:** Use base models’ OOF predictions as features; train a shallow meta-learner (ridge / linear / tiny GBDT).

### Steps

1. For each fold `k`: train base models on train_k; generate predictions on val_k. Concatenate all val_k → OOF matrix `P` (size `N x M`).
2. Train meta-model on `(P, y)` — **ridge** is a good first choice (handles collinear tree preds).
3. **Never** train meta-model on in-sample base predictions (same rows used to fit bases).
4. For **final inference:** fit each base model on **full** approved training window; get pred vector `p`; meta prediction `y_hat = meta.predict(p)`.
5. `y_hat` → portfolio weights; validate.

**When to use:** When blend shape is not well captured by a single linear mix of z-scores (still start with ridge meta for stability).

---

## Method 5 — Rank ensemble (robust to scale mismatch)

**Idea:** Trees and MLPs often output different scales; ranks are comparable cross-sectionally.

### Steps

1. On each date, replace each model’s predictions with **cross-sectional rank** (or rank / (universe size − 1) to `[0,1]`).
2. Blend ranks: uniform average or weighted (Methods 2–3 on ranks).
3. Optionally apply your monotone mapping from rank → weight (same as you use for single-model scores).
4. Validate submission.

**When to use:** MLP vs GBDT scales disagree; IC unstable on raw scores.

---

## Method 6 — Multi-seed / multi-run average (one architecture)

**Idea:** Same model class, different seeds or bagged data — average predictions to reduce variance.

### Steps

1. Fix data and hyperparameters; train `K` times with seeds `1…K`.
2. At inference, average the `K` prediction vectors (per date, per stock).
3. Proceed to portfolio mapping as usual.

**When to use:** Cheap variance reduction when training is fast (e.g. shallow nets or small trees).

---

## Practical order to try

1. Method 1 (uniform, z-scored)  
2. Method 3 (optimized weights on OOF)  
3. Method 5 if MLP + trees misbehave on raw scale  
4. Method 4 if linear blends saturate  

---

## Pitfalls (align with `MEMORY.md`)

- **Leakage:** Blending weights fit on the same rows used to tune base models without OOF stacking inflates scores. Use OOF preds or a clean hold-out for both tuning and blending where possible.
- **Submission validity:** After any ensemble, you still need ≥30 names, max 10% per name, weights sum 1 ± 1e‑4, universe from `data/constituents.csv`.
- **Reproducibility:** Save `w`, seeds, and exact row sets used to fit the ensemble in your report appendix.

---

## Quick implementation checklist

- [ ] Export OOF `pred_*` columns from existing `run_*_roll_score.py` workflows (or add a small script that walks the same folds).
- [ ] One notebook or script: join preds → z-score or rank → blend → existing weight builder.
- [ ] Log blend weights and validation metric in `docs/experiment-runs.csv` when you lock a variant.
