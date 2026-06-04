# `feature_1_nicholai_extended`: model parameters, IC, live window vs walk-forward rolls

**Document generated:** local wall-clock **`2026-05-10 10:17:31`** (filename stamp `2026-05-10_101731`).  
**Feature module:** `feature_1_nicholai_extended.py` (`feature_1_nicholai_extended`). Some CSVs spell the module **`features_1_nicholai_extended`** (linear log); intent is the same extended panel.

**Sources of truth:** `docs/xgboost-experiment-runs.csv`, `docs/lgb-experiment-runs.csv`, `docs/random-forest-experiment-runs.csv`, `docs/linear-experiment-runs.csv`, `docs/mlp-experiment-runs.csv`, and roll / ensemble rows in `docs/experiment-runs.csv`.

---

## Single-model baselines (tuned or fixed hyperparameters)

| Model | Primary CSV reference | Parameters | IC / CV metrics | Live test **2026-05-06 → 2026-05-08** (where logged) |
|-------|----------------------|------------|-----------------|-------------------------------------------------------|
| **XGBoost** | `xgboost-experiment-runs.csv` (`xgboost(feature_1_nicholai_extended)`) | 800 trees, depth **7**, lr **0.03**, subsample **0.8**, colsample **0.8**, min_child_weight **10**, reg_λ **1**, γ **0**, ESR **30**, top-k **50**; `submissions/xgboost_extended.csv` | Validation **rank IC = 0.0665** | **P +6.164% | B +4.128% | excess +2.036%** (`results`) |
| **LightGBM** | `lgb-experiment-runs.csv` (`baseline_lightgbm`, `feature_1_nicholai_extended`) | **800** est, depth **5**, leaves **31**, lr **0.05**, min_child_samples **50**, min_split_gain **0**, ESR **40**; gbdt + defaults (subsample/colsample **0.8**, reg_λ **1**); top **50**; `submissions/lgb_extended.csv` | CV mean IC **0.0369** (std **0.0796**); holdout rank IC **0.0720**; best_iter **40** | Log: portfolio **+4.834%**, excess **+0.706%** (benchmark % not quoted on snippet) |
| **Random forest** | `random-forest-experiment-runs.csv` | **600 / 12 / 20**; split **2**, `sqrt` features, bootstrap + `max_samples` **0.8** defaults; `submissions/rf_tuned.csv` | CV mean IC **0.0244** (std **0.0873**) | **P +6.422% | B +4.128% | excess +2.294%** (`eval_start` / `eval_end`) |
| **ElasticNet** | `linear-experiment-runs.csv` (`features_1_nicholai_extended`) | elasticnet, **robust** scaler, **α = 0.001**, **l1_ratio = 0.5**; top **30**; `submission_ridge.csv` | CV mean IC **0.0139** (std **0.0977**) | **P +6.996% | B +4.128% | excess +2.868%** |
| **MLP** | `mlp-experiment-runs.csv` (`mlp(feature_1_nicholai_extended)`) | hidden **(64)**, α **3e-4**, lr **0.001**, max_iter **100**, batch **16384**, standard scaler, tol **1e-4**, max_train_days **504**; top **50**; `submissions/mlp_extended.csv` | Mean CV rank IC **0.0126** (std **0.0311**, n_folds=8) | `results`: portfolio **+3.140%**, excess **−0.988%** (benchmark not printed—**+4.128%** matches other live windows) |

Additional detail from CSV `results`:

- **XGB** roll-style aggregate in same row: mean excess **+0.6978 pp** vs benchmark over **20** walk-forward-style windows (**50%** positive).
- **Linear** notes also cite walk-forward mean excess **−0.7326 pp** (different protocol than single live window).

---

## Walk-forward score-roll (`run_*_roll_score`) — extended features only

Logged in **`docs/experiment-runs.csv`**. Geometry: **20** windows × **3** index sessions, step **7**, default **`--roll-end 20260424`**, first window **20250926–20250930**, last **20260422–20260424**. All use **`feature_1_nicholai_extended`**.

| Model | Command summary (from `results`) | Mean excess (pp) | Std | % win > 0 | Port. mean (pp) | Bench. mean (pp) | Write-up |
|-------|----------------------------------|------------------|-----|-----------|-----------------|------------------|----------|
| **XGB** | 800 / 7 / 0.03 / ss 0.8 / cs 0.8 / mcw 10 / λ1 / ESR 30 / **top_k 30** | **+0.6978** | 2.3100 | 50% | +1.1480 | +0.4502 | `docs/2026-05-10_164530_xgb-roll-feature-1-nicholai-extended.md` |
| **LGB** | 800 / 5 / 31 / 0.05 / min_child 50 / **top_k 30** | **+1.2441** | 3.0949 | 45% | +1.6943 | +0.4502 | `docs/2026-05-10_171500_lgb-roll-nicholai-extended-roll-end-default.md` |
| **RF** | driver defaults **600 / 12 / 20**, **top_k 30** | **+1.4762** | 2.4791 | 65% | +1.9264 | +0.4502 | `docs/2026-05-10_181200_rf-roll-nicholai-extended-roll-end-default.md` |

**MLP roll on `feature_1_nicholai_extended`:** no row in `docs/experiment-runs.csv`. Documented MLP roll with fixed Nicholai hparams uses **`features_1_nicholai`** (`docs/2026-05-06_181200_mlp-roll-features-1-nicholai-fixed-hparams.md`), not the extended module.

---

## Ensemble (extended features)

| Setup | Source | Blend / members | Per-member holdout rank IC (where given) | **2026-05-06 → 2026-05-08** |
|-------|--------|-------------------|------------------------------------------|-----------------------------|
| **xgb + lgb + rf + lin** | `docs/experiment-runs.csv` | `uniform_rank_pct`, top **30**, as-of **20260430**; all **`feature_1_nicholai_extended`** | xgb **0.0665**, lgb **0.0720**, rf **0.0886**, lin **0.0459**; blended holdout (rank-pct mean) **0.0833** | **P +6.013% | B +4.128% | excess +1.885%** (`submissions/ensemble_uniform_xgb_lgb_rf_lin_nicholai_extended_roll_hparams.csv`) |

---

## Caveats

1. **Roll vs live window:** roll table uses **20** evaluation windows; **05-06–05-08** is one **3-day** `score_submission` window on a specific CSV.
2. **Top-k:** roll rows use **30** names; several baseline CSV rows use **50**—not directly comparable without re-scoring the same file.
3. **LGB ESR:** tuned row uses ESR **40**; roll command used ESR **30** in the documented driver.
4. **Linear module name:** CSV column `features_1_nicholai_extended` vs import `feature_1_nicholai_extended`—align when reproducing commands.

---

*Compiled from repository experiment CSVs; timestamp reflects document creation time.*
