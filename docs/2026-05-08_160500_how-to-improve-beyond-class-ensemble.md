# How to improve your pipeline (and what “beating the class ensemble” really means)

This note collects practical guidance aligned with this repo’s ensemble tooling (`baseline_ensemble_uniform.py`, locked launchers) and the professor’s **class ensemble** (aggregate submitted weights → top 50 → renormalize).

---

## 1. Know what you are competing with

**Class ensemble (professor recipe):**

- Sum **portfolio weights** per stock **across all student submissions** (multiple sessions).
- Take **top 50** names by aggregated weight.
- **Renormalize** weights to sum to 1.

That is **crowd consensus over final portfolios**, not the same thing as blending **model scores** with `uniform` or `simplex_*` in `baseline_ensemble_uniform.py`. Consensus tends to **diversify away idiosyncratic noise** and overweight names many models agree on—often a **strong, smooth** benchmark to beat in a short live window.

**Your ensemble (score blend → portfolio):**

- Each member produces **scores** (or you blend in prediction space), then you apply **top‑K** and the **10% cap** rule.

Different object → different behavior; don’t expect “more trees in sklearn” to replicate the class mechanic.

---

## 2. High‑leverage improvements (do these first)

### 2.1 One horizon, one target per blend

When mixing `--xgb-features`, `--lgb-features`, `--lin-features`, `--mlp-features`, use the **same** feature module (or at least the **same `FORWARD_HORIZON` and target definition**) unless you have a deliberate research reason.

- Mismatch (`features_1` vs `features_1_nic_3days`) changes **train/val calendars** and **labels**. Blending then mixes **incomparable** objectives.
- Fix: e.g. **`features_1_nic_3days` for all members** when the competition target is the 3‑day setup.

### 2.2 Drop or fix members that don’t rank

- If holdout **rank IC** is ~0 or **NaN** (e.g. **constant predictions** after ElasticNet), that member **does not help**; with **`uniform`** it can still dilute or distort z‑scores.
- Fix: tune α / l1 / scaler on the **same** panel; or **remove** `lin` / weak `mlp` from `--models`.

### 2.3 Match blend method to the goal

- **`uniform`**: simple average of **per‑date cross‑sectional z‑scores**. Every member counts equally; weak members hurt.
- **`simplex_mse`**: nonnegative weights on **raw** preds to minimize **MSE** vs `y`; can put **all weight on one model** if others only hurt MSE—even if their rank IC is okay.
- **`simplex_ic`**: weights tuned for **validation rank IC** on **z‑scored** preds; often closer to “good for top‑K stock picking” than MSE.

Try **IC‑oriented** blending if your goal is ranking, not level prediction.

### 2.4 Validate like the grade, not like a leaderboard hack

- Use **multiple** non‑overlapping **forward** windows; report **mean / std of excess return**, not one lucky slice.
- Rank IC on one holdout is **noisy**; use **rolling CV** (`--cv-folds` ≥ 2) when tuning.

### 2.5 Mimic the *class* aggregation on **your** models only

If you want the *spirit* of the professor ensemble **without** other students’ files:

1. Train **K** **meaningfully diverse** configs (not 20 tiny epsilon tweaks to the same GBDT).
2. For each config, produce a **full legal submission** (same rules: ≥30 names, caps, sum to 1).
3. **Sum weights per ticker** across those K portfolios.
4. **Top 50** by total weight, **renormalize** to 1 (adjust if you must respect min 30 / max 10%—the course rule is 30 names minimum; professor example used 50—match whatever you’re emulating).

This is closer to **consensus over picks** than stacking correlated tree scores.

---

## 3. Trees vs linear: what we’ve seen in *this* repo

Empirically on your **3‑day** panels, **XGB + LGB** often carried holdout IC and grabbed most **`simplex_mse`** weight; **MLP** and some **ElasticNet** setups were weak or **flat** (undefined Spearman). That is **setup‑specific**, not a law that trees always win.

**Many extra tree models** with the **same features** and family (many similar GBDTs) are usually **highly correlated** → **diminishing returns**. Prefer **diversity**: different **feature engineering**, **targets** (if valid), or **error profiles**—not ten clone models.

---

## 4. Why some students can beat the class ensemble (you won’t know their exact recipe)

Without their code/submissions, only **mechanisms** are knowable:

- **Stronger signal** + correct **as-of** / no leakage.
- **Different exposures** than the crowd: consensus wrong for **that** week → differentiated portfolios win **sometimes** (higher **variance**).
- **More concentrated** conviction within rules (still min names, max weight): can **amplify** outcomes **both ways**.
- **Short eval windows** add **noise**: a minority **will** beat a diversified aggregate **by chance** even if long‑run skill is similar.

Treat one hot eval as **weak evidence** of permanent edge.

---

## 5. Checklist before the next submission

- [ ] Same feature module / horizon across all ensemble members (unless intentionally experimental).
- [ ] Each member has **finite, positive** holdout rank IC (or drop it).
- [ ] Tried **`simplex_ic`** (or class‑style weight aggregation) if **`uniform`** + extra models hurt.
- [ ] **Walk‑forward** or multi‑window **excess return** report, not a single `score_submission` date range.
- [ ] **`python validate_submission.py <file>`** before upload.

---

## 6. Commands worth repeating

```bash
# Full legal check
python validate_submission.py submissions/your_file.csv

# Ensemble with aligned 3d features (example)
python baseline_ensemble_uniform.py \
  --models xgb,lgb,mlp \
  --blend-method simplex_ic \
  --xgb-features features_1_nic_3days \
  --lgb-features features_1_nic_3days \
  --mlp-features features_1_nic_3days \
  --as-of 20260430 --out submissions/try.csv
```

Locked recipe (includes tuned XGB block): `ensemble_uniform_locked_nic3d_xgb_tuned.py`.

---

*Written for the CSI500 spring competition codebase; adjust names/paths if your branch differs.*
