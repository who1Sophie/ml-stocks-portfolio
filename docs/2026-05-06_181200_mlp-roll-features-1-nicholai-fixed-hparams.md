# MLP walk-forward roll (20 windows, `features_1_nicholai`, tuned fixed hparams)

## Command

```bash
python run_mlp_roll_score.py \
  --features-module features_1_nicholai \
  --roll-end-latest \
  --out-dir submissions/mlp_roll_nicholai_mlp_hps \
  --alphas 3e-4 \
  --learning-rate-init 0.003 \
  --max-iter 100 \
  --hidden 128,64 \
  --max-train-days 504
```

## Hyperparameters (prior `baseline_mlp.py` sweep)

Selected by highest mean CV rank IC across 8 folds (tie-break: lower std); same values as the Nicholai tuning row in `docs/mlp-experiment-runs.csv`.

| Knob | Value |
|------|--------|
| `hidden_layer_sizes` | (128, 64) |
| `alpha` | 3e-4 |
| `learning_rate_init` | 0.003 |
| `max_iter` | 100 |
| `max_train_days` | 504 |

## Implicit defaults

| Item | Value |
|------|--------|
| Feature module | `features_1_nicholai` |
| Windows | 20 |
| Window length | 3 **index** trading sessions |
| Step between starts | 7 index sessions |
| Roll anchor | `--roll-end-latest` (last window ends on last index date in `data/index.parquet`) |
| Per-window baseline | `baseline_mlp.py` with **`--no-hparam-sweep`** (injected by `run_mlp_roll_score.py` unless `--mlp-sweep`) |
| Train label boundary | Supervised rows with `date ≤` as-of minus `FORWARD_HORIZON` (5) **stock** sessions — same geometry as LightGBM / XGB rolls |

## Run banner (excerpt)

```text
>> Walk-forward: 20 windows × 3 trading days (step=7)
   first window 20251010 → 20251014  |  last 20260428 → 20260430
>> Window selection: deterministic index sessions; anchor: --roll-start, or --roll-end-latest (last index date), or default --roll-end 20260424.
>> Train boundary (baseline_mlp + features_1_nicholai): supervised rows have date ≤ as-of minus 5 stock-market sessions; see column train_latest_row_date in the summary CSV.
>> Rolling score: injecting --no-hparam-sweep per window (use --mlp-sweep to tune each window).
```

## Per-window results (percentage points)

Returns and excess are **percentage points** as printed by `score_submission.score_window` (portfolio / benchmark / excess vs CSI500 index over each window). `train_latest_row_date` is the last supervised **stock** row date used for training before that window’s `as-of` (from `roll_summary.csv`).

| win | as_of | train_latest_row_date | score window | portfolio % | benchmark % | excess % |
|----|--------|------------------------|--------------|------------|-------------|----------|
| 00 | 20251010 | 2025-09-25 | 2025-10-10 → 2025-10-14 | -4.5183 | -4.6904 | +0.1720 |
| 01 | 20251021 | 2025-10-14 | 2025-10-21 → 2025-10-23 | +0.2332 | +1.0370 | -0.8039 |
| 02 | 20251030 | 2025-10-23 | 2025-10-30 → 2025-11-03 | -1.5488 | -1.9699 | +0.4211 |
| 03 | 20251110 | 2025-11-03 | 2025-11-10 → 2025-11-12 | -1.2301 | -1.1553 | -0.0747 |
| 04 | 20251119 | 2025-11-12 | 2025-11-19 → 2025-11-21 | -5.4579 | -4.6652 | -0.7928 |
| 05 | 20251128 | 2025-11-21 | 2025-11-28 → 2025-12-02 | +1.3949 | +1.2806 | +0.1144 |
| 06 | 20251209 | 2025-12-02 | 2025-12-09 → 2025-12-11 | -0.7964 | -1.2475 | +0.4511 |
| 07 | 20251218 | 2025-12-11 | 2025-12-18 → 2025-12-22 | +2.8138 | +1.6507 | +1.1631 |
| 08 | 20251229 | 2025-12-22 | 2025-12-29 → 2025-12-31 | -0.6579 | +0.0903 | -0.7482 |
| 09 | 20260109 | 2025-12-31 | 2026-01-09 → 2026-01-13 | +4.8164 | +3.1507 | +1.6657 |
| 10 | 20260120 | 2026-01-13 | 2026-01-20 → 2026-01-22 | +1.7091 | +1.2023 | +0.5068 |
| 11 | 20260129 | 2026-01-22 | 2026-01-29 → 2026-02-02 | -4.8386 | -6.5586 | +1.7201 |
| 12 | 20260209 | 2026-02-02 | 2026-02-09 → 2026-02-11 | +3.3611 | +2.2022 | +1.1589 |
| 13 | 20260226 | 2026-02-11 | 2026-02-26 → 2026-03-02 | +1.2530 | +1.5336 | -0.2806 |
| 14 | 20260309 | 2026-03-02 | 2026-03-09 → 2026-03-11 | +0.6437 | +0.5143 | +0.1294 |
| 15 | 20260318 | 2026-03-11 | 2026-03-18 → 2026-03-20 | -1.2779 | -3.1935 | +1.9155 |
| 16 | 20260327 | 2026-03-20 | 2026-03-27 → 2026-03-31 | -1.4632 | -0.3246 | -1.1387 |
| 17 | 20260408 | 2026-03-31 | 2026-04-08 → 2026-04-10 | +9.0563 | +5.2602 | +3.7961 |
| 18 | 20260417 | 2026-04-10 | 2026-04-17 → 2026-04-21 | +2.7424 | +1.1032 | +1.6392 |
| 19 | 20260428 | 2026-04-21 | 2026-04-28 → 2026-04-30 | +1.1177 | +0.6080 | +0.5097 |

Per-window submission CSVs: `submissions/mlp_roll_nicholai_mlp_hps/submission_mlp_asof_<YYYYMMDD>_win<NN>.csv`.

## Aggregates (script output)

**Excess vs benchmark (% points)**

- mean: **+0.5762**
- std: **1.1861**
- min: **-1.1387**
- max: **+3.7961**
- **% windows with excess > 0: 70.0% (14 / 20)**

**Portfolio / benchmark (% points)**

- portfolio: mean **+0.3676**, min **-5.4579**, max **+9.0563**
- benchmark: mean **-0.2086**, min **-6.5586**, max **+5.2602**

Log tail:

```text
Wrote submissions/mlp_roll_nicholai_mlp_hps/roll_summary.csv
Wrote submissions/mlp_roll_nicholai_mlp_hps/roll_aggregate.csv
```

## Outputs (repo-relative)

- `submissions/mlp_roll_nicholai_mlp_hps/roll_summary.csv` — one row per window with `train_latest_row_date`, paths, excess, etc.
- `submissions/mlp_roll_nicholai_mlp_hps/roll_aggregate.csv` — single-row aggregate summary
- `submissions/mlp_roll_nicholai_mlp_hps/submission_mlp_asof_*.csv` — per-window portfolios

## Notes

- Same **index-calendar** window layout as `run_lgb_roll_score.py` / `run_xgb_roll_score.py` (deterministic; not sampled). For a LightGBM run on the same geometry with `features_1`, see **`docs/2026-05-06_161500_lgb-roll-walkforward-lr004.md`** (different model, features, and hparams — not a controlled A/B unless those align).
- Tabular run log row: **`docs/experiment-runs.csv`** (2026-05-06, `features_1_nicholai`).
- **`features_1_nicholai`** may delegate to `features_1` in a fresh clone until you replace it with Nicholai-specific definitions.

---

*Source: `roll_summary.csv` and user-captured terminal output, 2026-05-06.*
