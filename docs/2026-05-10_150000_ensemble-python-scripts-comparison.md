# Ensemble Python scripts — what each file does

All **locked** drivers ultimately call `baseline_ensemble_uniform.py` (except the walk-forward runner, which **subprocesses** a locked script). That baseline implements training for **`xgb` / `lgb` / `mlp` / `lin` / `rf`**, optional rolling CV, multiple **blend methods**, and the shared **portfolio** rule (top‑K, 10% cap, ≥30 names).

| File | Role | Members | Feature module(s) | Blend (default) | `top_k` | `cv_folds` | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_ensemble_uniform.py` | **Core library + CLI** | Any subset of `xgb,lgb,mlp,lin,rf` | Per-model flags (`--xgb-features`, …) | `uniform` (z-score mean); also `uniform_rank_pct`, `perf_softmax_ic`, `simplex_mse`, `simplex_ic` | 50 | 8 | Full flexibility; all other rows are thin wrappers or data-driven argv builders. |
| `ensemble_uniform_locked.py` | Locked recipe | `xgb,lgb,mlp` | `features_1_nicholai` (each) | `uniform` | 50 | 8 | Tuned XGB/LGB + MLP; same Method‑1 recipe as docstring. |
| `ensemble_uniform_locked_trees.py` | Locked, **no sklearn MLP** | `xgb,lgb` only | `features_1_nicholai` | `uniform` | 50 | 8 | Same tree hparams as `ensemble_uniform_locked.py`; avoids importing MLP path. |
| `ensemble_uniform_locked_nic3d_xgb_tuned.py` | Locked **3-day** stack | `xgb,lgb,mlp,lin,rf` | **`features_1_nic_3days`** (all) | Configurable (`BLEND_METHOD`, default `uniform`) | **30** | 8 | XGB tuned for 3‑day target; LGB block differs from `ensemble_uniform_locked` (e.g. more estimators); linear locked **ElasticNet + robust**; RF tuned; optional `--models` override via extra argv (see module docstring). |
| `ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py` | Locked **extended features**, roll-aligned hparams | `xgb,lgb,rf,lin` (**no MLP**) | **`feature_1_nicholai_extended`** (all) | `uniform` | 30 | **0** | Hparams documented to mirror `run_*_roll_score.py` baselines; **no** 8-fold CV inside this run (parity with roll `--cv-folds 0`). |
| `ensemble_uniform_features_new_from_experiment_csvs.py` | **CSV-driven** hparams | `xgb,lgb,rf,lin` | **`features_new`** (all) | `uniform` | From XGB CSV row **`top_k`**, else 50 | 0 | Reads latest matching rows in `docs/xgboost-experiment-runs.csv`, `docs/lgb-experiment-runs.csv`, `docs/random-forest-experiment-runs.csv`, `docs/linear-experiment-runs.csv`; RF row is “last experiment” if no `features_new`-specific RF row. |
| `run_ensemble_uniform_locked_roll_score.py` | **Walk-forward evaluator** | *(uses default locked script)* | Indirect: default subprocess = `ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py` | Forwarded to subprocess | Per window | N/A | Builds rolling windows, runs ensemble **per `as-of`**, writes per-window CSVs, calls `score_window` / `score_submission.py` logic, writes `roll_summary.csv` + `roll_aggregate.csv`. Not a second ensemble implementation. |

## Blend methods (only in `baseline_ensemble_uniform.py`)

- **`uniform`** — Cross-sectional z-score each model’s predictions **per date**, then equal mean (Method 1).
- **`uniform_rank_pct`** — Per date, rank-percentile each member to [0,1], then mean.
- **`perf_softmax_ic`** — Nonnegative weights from softmax of holdout (or `--member-metric-values`) rank IC; **only with `--cv-folds` 0 or 1** (code rejects CV ≥ 2 for this blend).
- **`simplex_mse` / `simplex_ic`** — Optimize nonnegative weights on holdout (MSE on raw preds vs rank IC on z-scored preds).

Locked wrappers either omit `--blend-method` (→ `uniform`) or set it explicitly (`nic3d` file sets `BLEND_METHOD`; roll extended sets `uniform`).

## Quick “which script should I run?”

- **Default Nicholai features, XGB+LGB+MLP, tuned constants in-repo:** `ensemble_uniform_locked.py`
- **Trees only (lighter deps / no MLP):** `ensemble_uniform_locked_trees.py`
- **3-day label / `features_1_nic_3days` / five-way stack:** `ensemble_uniform_locked_nic3d_xgb_tuned.py`
- **Extended feature module + same hparams as roll baselines, four members:** `ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py`
- **Always take hparams from experiment CSVs for `features_new`:** `ensemble_uniform_features_new_from_experiment_csvs.py`
- **Stress-test that stack over many `as-of` windows:** `run_ensemble_uniform_locked_roll_score.py`

## Reproducibility pointer

Any stack you submit should be tied to **one** of these entrypoints (or explicit `baseline_ensemble_uniform.py` argv), plus matching **`--as-of`** and feature module versions, per course README §10.
