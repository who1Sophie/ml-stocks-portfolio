# MLP walk-forward roll: fixed hyperparameters (`features_1`)

Experiment write-up: rolling evaluation with `run_mlp_roll_score.py`, fixed MLP settings per window (`--no-hparam-sweep` injected by default).

**Timezone note:** wall time in the filename is local convention for sorting under `docs/`; exact clock time of the run was not recorded in the log below.

---

## Command

```bash
python run_mlp_roll_score.py \
  --alphas 3e-4 \
  --learning-rate-init 3e-3 \
  --max-iter 100 \
  --hidden 128,64 \
  --roll-end-latest
```

Implicit defaults from the script (unless changed locally): `features_module=features_1`, `n_windows=20`, `window_trading_days=3`, `window_step=7`, `--no-hparam-sweep` per window unless `--mlp-sweep`.

---

## Run log (console)

```
>> Walk-forward: 20 windows × 3 trading days (step=7)
   first window 20251010 → 20251014  |  last 20260428 → 20260430
>> Window selection: deterministic index sessions; anchor: --roll-start, or --roll-end-latest (last index date), or default --roll-end 20260424.
>> Train boundary (baseline_mlp + features_1): supervised rows have date ≤ as-of minus 5 stock-market sessions; see column train_latest_row_date in the summary CSV.
>> Rolling score: injecting --no-hparam-sweep per window (use --mlp-sweep to tune each window).
```

---

## Per-window returns (evaluation windows)

Returns are **percentage points** (e.g. `+0.17` means +0.17%).

| win | as-of   | score window (ISO)     | sessions | portfolio % | benchmark % | excess % |
|----:|---------|-------------------------|---------:|------------:|------------:|---------:|
| 0  | 20251010 | 2025-10-10 → 2025-10-14 | 3 | -4.5183 | -4.6904 | +0.1720 |
| 1  | 20251021 | 2025-10-21 → 2025-10-23 | 3 | +0.2332 | +1.0370 | -0.8039 |
| 2  | 20251030 | 2025-10-30 → 2025-11-03 | 3 | -1.5488 | -1.9699 | +0.4211 |
| 3  | 20251110 | 2025-11-10 → 2025-11-12 | 3 | -1.2301 | -1.1553 | -0.0747 |
| 4  | 20251119 | 2025-11-19 → 2025-11-21 | 3 | -5.4579 | -4.6652 | -0.7928 |
| 5  | 20251128 | 2025-11-28 → 2025-12-02 | 3 | +1.3949 | +1.2806 | +0.1144 |
| 6  | 20251209 | 2025-12-09 → 2025-12-11 | 3 | -0.7964 | -1.2475 | +0.4511 |
| 7  | 20251218 | 2025-12-18 → 2025-12-22 | 3 | +2.8138 | +1.6507 | +1.1631 |
| 8  | 20251229 | 2025-12-29 → 2025-12-31 | 3 | -0.6579 | +0.0903 | -0.7482 |
| 9  | 20260109 | 2026-01-09 → 2026-01-13 | 3 | +4.8164 | +3.1507 | +1.6657 |
| 10 | 20260120 | 2026-01-20 → 2026-01-22 | 3 | +1.7091 | +1.2023 | +0.5068 |
| 11 | 20260129 | 2026-01-29 → 2026-02-02 | 3 | -4.8386 | -6.5586 | +1.7201 |
| 12 | 20260209 | 2026-02-09 → 2026-02-11 | 3 | +3.3611 | +2.2022 | +1.1589 |
| 13 | 20260226 | 2026-02-26 → 2026-03-02 | 3 | +1.2530 | +1.5336 | -0.2806 |
| 14 | 20260309 | 2026-03-09 → 2026-03-11 | 3 | +0.6437 | +0.5143 | +0.1294 |
| 15 | 20260318 | 2026-03-18 → 2026-03-20 | 3 | -1.2779 | -3.1935 | +1.9155 |
| 16 | 20260327 | 2026-03-27 → 2026-03-31 | 3 | -1.4632 | -0.3246 | -1.1387 |
| 17 | 20260408 | 2026-04-08 → 2026-04-10 | 3 | +9.0563 | +5.2602 | +3.7961 |
| 18 | 20260417 | 2026-04-17 → 2026-04-21 | 3 | +2.7424 | +1.1032 | +1.6392 |
| 19 | 20260428 | 2026-04-28 → 2026-04-30 | 3 | +1.1177 | +0.6080 | +0.5097 |

---

## Per-window detail (train cutoff and submission path)

| window_ix | as-of   | train_latest_row_date | window (YYYYMMDD) | trading_days | portfolio % | benchmark % | excess % | submission |
|----------:|---------|----------------------|-------------------|-------------:|------------:|------------:|---------:|------------|
| 0 | 20251010 | 2025-09-25 | 20251010-20251014 | 3 | -4.5183 | -4.6904 | 0.1720 | `submissions/mlp_roll/submission_mlp_asof_20251010_win00.csv` |
| 1 | 20251021 | 2025-10-14 | 20251021-20251023 | 3 | 0.2332 | 1.0370 | -0.8039 | `submissions/mlp_roll/submission_mlp_asof_20251021_win01.csv` |
| 2 | 20251030 | 2025-10-23 | 20251030-20251103 | 3 | -1.5488 | -1.9699 | 0.4211 | `submissions/mlp_roll/submission_mlp_asof_20251030_win02.csv` |
| 3 | 20251110 | 2025-11-03 | 20251110-20251112 | 3 | -1.2301 | -1.1553 | -0.0747 | `submissions/mlp_roll/submission_mlp_asof_20251110_win03.csv` |
| 4 | 20251119 | 2025-11-12 | 20251119-20251121 | 3 | -5.4579 | -4.6652 | -0.7928 | `submissions/mlp_roll/submission_mlp_asof_20251119_win04.csv` |
| 5 | 20251128 | 2025-11-21 | 20251128-20251202 | 3 | 1.3949 | 1.2806 | 0.1144 | `submissions/mlp_roll/submission_mlp_asof_20251128_win05.csv` |
| 6 | 20251209 | 2025-12-02 | 20251209-20251211 | 3 | -0.7964 | -1.2475 | 0.4511 | `submissions/mlp_roll/submission_mlp_asof_20251209_win06.csv` |
| 7 | 20251218 | 2025-12-11 | 20251218-20251222 | 3 | 2.8138 | 1.6507 | 1.1631 | `submissions/mlp_roll/submission_mlp_asof_20251218_win07.csv` |
| 8 | 20251229 | 2025-12-22 | 20251229-20251231 | 3 | -0.6579 | 0.0903 | -0.7482 | `submissions/mlp_roll/submission_mlp_asof_20251229_win08.csv` |
| 9 | 20260109 | 2025-12-31 | 20260109-20260113 | 3 | 4.8164 | 3.1507 | 1.6657 | `submissions/mlp_roll/submission_mlp_asof_20260109_win09.csv` |
| 10 | 20260120 | 2026-01-13 | 20260120-20260122 | 3 | 1.7091 | 1.2023 | 0.5068 | `submissions/mlp_roll/submission_mlp_asof_20260120_win10.csv` |
| 11 | 20260129 | 2026-01-22 | 20260129-20260202 | 3 | -4.8386 | -6.5586 | 1.7201 | `submissions/mlp_roll/submission_mlp_asof_20260129_win11.csv` |
| 12 | 20260209 | 2026-02-02 | 20260209-20260211 | 3 | 3.3611 | 2.2022 | 1.1589 | `submissions/mlp_roll/submission_mlp_asof_20260209_win12.csv` |
| 13 | 20260226 | 2026-02-11 | 20260226-20260302 | 3 | 1.2530 | 1.5336 | -0.2806 | `submissions/mlp_roll/submission_mlp_asof_20260226_win13.csv` |
| 14 | 20260309 | 2026-03-02 | 20260309-20260311 | 3 | 0.6437 | 0.5143 | 0.1294 | `submissions/mlp_roll/submission_mlp_asof_20260309_win14.csv` |
| 15 | 20260318 | 2026-03-11 | 20260318-20260320 | 3 | -1.2779 | -3.1935 | 1.9155 | `submissions/mlp_roll/submission_mlp_asof_20260318_win15.csv` |
| 16 | 20260327 | 2026-03-20 | 20260327-20260331 | 3 | -1.4632 | -0.3246 | -1.1387 | `submissions/mlp_roll/submission_mlp_asof_20260327_win16.csv` |
| 17 | 20260408 | 2026-03-31 | 20260408-20260410 | 3 | 9.0563 | 5.2602 | 3.7961 | `submissions/mlp_roll/submission_mlp_asof_20260408_win17.csv` |
| 18 | 20260417 | 2026-04-10 | 20260417-20260421 | 3 | 2.7424 | 1.1032 | 1.6392 | `submissions/mlp_roll/submission_mlp_asof_20260417_win18.csv` |
| 19 | 20260428 | 2026-04-21 | 20260428-20260430 | 3 | 1.1177 | 0.6080 | 0.5097 | `submissions/mlp_roll/submission_mlp_asof_20260428_win19.csv` |

---

## Aggregates (percentage points)

**Excess vs CSI500 (benchmark)**

- mean: **+0.5762**
- std: **1.1861**
- min: **-1.1387**
- max: **+3.7961**
- windows with excess greater than zero: **70.0%** (14 / 20)

**Portfolio and benchmark (level returns over the same windows)**

- portfolio: mean **+0.3676**, min **-5.4579**, max **+9.0563**
- benchmark: mean **-0.2086**, min **-6.5586**, max **+5.2602**

---

## Outputs

| File | Role |
|------|------|
| `submissions/mlp_roll/roll_summary.csv` | Machine-readable copy of the per-window table |
| `submissions/mlp_roll/roll_aggregate.csv` | One row of roll-level aggregates |

---

*Source: user-captured terminal output from `run_mlp_roll_score.py`.*
