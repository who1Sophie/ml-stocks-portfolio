# Model selection & walk-forward self-test workflow

This note merges the **planned procedure** (multi-fold tuning, rolling evaluation) with **practical safeguards** so the workflow stays honest for the CSI500 project self-test and report.

---

## 1. Goals

- Pick **hyperparameters** with **time-series cross-validation** (several folds), not a single lucky validation slice.
- Evaluate **out-of-sample behavior** with **rolling windows** and a metric aligned with the competition (e.g. **excess vs CSI500**), while keeping **no look-ahead** in features, labels, and as-of dates.
- Compare **feature sets** and **model families** (MLP vs XGBoost) without turning every evaluation window into an implicit “meta training set.”

---

## 2. Core procedure (your plan)

### Phase A — Hyperparameter selection (CV on history)

1. Run the baseline tuning path (e.g. `tune_bsl_xgboost.py` with `--cv-folds K`, or an equivalent MLP loop) over a **defined grid** of hyperparameters.
2. For each candidate, record **rank IC per fold** (or mean daily rank IC across each validation segment, consistent with your script).
3. **Choose one winner** using **both**:
   - **Highest mean CV IC** (primary), and  
   - **Lowest IC standard deviation across folds** (stability; use as tie-break or joint criterion).

Lock this chosen hyperparameter vector **before** Phase B.

### Phase B — Rolling-window evaluation (walk-forward)

1. Define non-overlapping (or minimally overlapping) **test windows** in calendar time (e.g. 2026-04-01→04-09, 04-08→04-16, …).
2. For **each** window:
   - Use **only** information available **before** that window to produce **portfolio weights** (correct `as-of`, embargo vs 5-day horizon, universe from `constituents.csv`).
   - **Weights must correspond to the decision time **before** the window** — i.e. no future prices in features, no training on labels that overlap the test window.
3. Aggregate results: e.g. **mean return** (and **excess vs benchmark** if using `score_submission`-style scoring) across windows.

### Phase C — Compare feature sets & models

Repeat **Phase A → Phase B** for:

- Different **feature modules** (e.g. `features_orig` vs `features_1`), and  
- Different **learners** (MLP vs XGBoost),

using the **same CV geometry** (fold lengths, embargo) where possible so comparisons are fair.

### Phase D — Submission choice

After narrowing candidates, pick **one** configuration to submit (single feature set + single model + fixed hyperparameters), consistent with reproducibility rules in `README.md` / `MEMORY.md`.

---

## 3. Advice integrated into the workflow

### 3.1 Pre-register the selection rule

Write down **before** viewing results:

- Primary metric: **mean CV rank IC**.  
- Tie-breakers: e.g. **lower std** among candidates within a small IC gap (similar idea to `mean_ic_tie_tol` in `tune_bsl_xgboost.py`).  
- What you do if two configs are “effectively tied” (report both or use a fixed random seed / secondary criterion).

This reduces **post-hoc tweaking** after seeing which combo wins on returns.

### 3.2 IC vs return

- **CV rank IC** is a **ranking** objective on forward returns in validation slices.  
- **Rolling mean return** (especially **excess vs CSI500**) is closer to grading.

Expect **some mismatch**: the highest-IC model is **not** guaranteed to maximize realized return. In the report, state clearly that IC was used for **selection** and return for **economic sanity check**.

### 3.3 Rolling windows and selection bias

- If you **only** have a few April windows and you **iterate** many grids / features / models until something looks great on **those same windows**, you **overfit the evaluation protocol**.  
- **Mitigation:**  
  - Use **Phase A (CV)** on **earlier** data to lock hyperparameters; use rolling windows mainly as a **stability** check.  
  - If possible, keep a **final short segment** or last window **unused** during all grid search and model shopping; run the **single locked** config there **once**.

### 3.4 Report more than the mean

For rolling tests, report:

- **Mean** portfolio / benchmark / **excess** return across windows.  
- **Dispersion**: std, min/max, or a small table **per window**.  

A good average with one catastrophic window is different from consistently modest edge.

### 3.5 Weights “before the window” — clarify refit vs frozen

- **Preferred (walk-forward):** For each as-of, **refit** (or update) the model using **only** training data up to that as-of (minus embargo vs label horizon), with **fixed** hyperparameters from Phase A; then generate weights.  
- **Frozen-weights stress test (optional):** Holding weights constant across multiple windows is a different experiment; state it explicitly if you do it.

### 3.6 Data hygiene (from project memory)

- Align **5-day forward target** with **features at `t`**; respect **embargo** between train and validation.  
- Run **`python validate_submission.py <file>`** before any submission.  
- Refresh **`download_data.py --update`** through the submission deadline when required.

---

## 4. Minimal checklist before Submission 1

- [ ] Hyperparameters chosen by **mean CV IC** (+ stability / tie rule), **documented**.  
- [ ] Rolling walk-forward uses **as-of** weights with **no label/feature leakage**.  
- [ ] Report **IC story** and **return story** separately; show **per-window** results, not only the mean.  
- [ ] One **final** locked pipeline (scripts + seeds + feature module) that reproduces the submitted CSV.  
- [ ] **`validate_submission.py`** passes on the submitted file.

---

## 5. Related repo entry points

- XGBoost tuning + CV: `tune_bsl_xgboost.py` (`--cv-folds`, tie tolerance).  
- MLP + optional CV: `baseline_mlp.py` (`--cv-folds`, `--no-hparam-sweep`, `--features-module`).  
- Rolling train + score helper: `run_mlp_roll_score.py` (forwards extra flags to `baseline_mlp.py`).  
- Local P&amp;L vs benchmark: `score_submission.py` (`score_window`).  
- Rules & pitfalls: `MEMORY.md`, `README.md`.

---

*Compiled from the agreed workflow and methodological notes; adjust dates and concrete window lists to match your actual runs.*
