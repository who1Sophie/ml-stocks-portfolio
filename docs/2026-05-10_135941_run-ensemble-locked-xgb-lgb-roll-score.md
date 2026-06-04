# Walk-forward rolling score: **`run_ensemble_locked_xgb_lgb_roll_score.py`**

**Captured:** **`2026-05-10 13:59:41`** (`2026-05-10_135941`)

## Purpose

[`run_ensemble_locked_xgb_lgb_roll_score.py`](../run_ensemble_locked_xgb_lgb_roll_score.py) performs a **walk-forward backtest** of the **tree-only** ensemble defined in [`ensemble_locked_xgb_lgb_features_new.py`](../ensemble_locked_xgb_lgb_features_new.py): **XGBoost + LightGBM** on **`features_new`** (extended Nicholai stack + configurable column groups via **`FEATURES_NEW_GROUPS`**), with tree hyperparameters aligned to **`docs/experiment-runs.csv`** (2026-05-10 extended roll rows for `run_xgb_roll_score` / `run_lgb_roll_score`).

For each dated window it:

1. Subprocesses the locked ensemble with **`--as-of`** equal to that window’s **first** index session (portfolio decided at window open).
2. Writes one submission CSV per window under **`--out-dir`**.
3. Scores holdings with **`score_window`** (**same mathematics as **`score_submission.py`**) over the window’s **`[start, end]`** index dates.

Geometry matches the other ensemble / XGB / LGB roll drivers: **5 consecutive index sessions** per score window (**Mon–Fri style on the CSI index calendar**, i.e. five successive **index** trading days in your data—not a separate western-weekday calendar), **`window_step`** **7** sessions between successive window starts, and a **short final window** anchored to **`--roll-end`** by default (**4** sessions **20260427→20260430** when **`--roll-end 20260430`**).

---

## What the driver is *not*

- It does **not** implement training logic; hyperparameters live in **`ensemble_locked_xgb_lgb_features_new.py`** (which forwards to **`baseline_ensemble_uniform.py`**).
- It does **not** replace **`run_ensemble_uniform_locked_roll_score.py`**, which targets **`ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py`** (xgb+lgb+rf+lin) and uses different default **`submission_*.csv`** filenames and **`--out-dir`**.

---

## Default geometry (matches sibling roll scripts)

| Knob | Default | Role |
|------|---------|------|
| `n_windows` | **20** | Count of rolling evaluation windows |
| `window_trading_days` | **5** | Length of each score window (**all but** the last), in **index** sessions |
| `window_step` | **7** | Sessions between successive window **starts** |
| `roll_end` | **`20260430`** | Anchors placement so the **final** scored interval ends this session |
| `last_window_trading_days` | **4** | Only the **last** window uses this length (**20260427→20260430** in typical data around Labour holiday) |

The printed banner includes **first → last** window date codes from **`build_roll_runs`** in **`run_mlp_roll_score.py`** (supports **`last_window_trading_days`**).

**Training / label cutoff text:** **`train_latest_row_date`** uses **`features_new.FORWARD_HORIZON`** (5 stock sessions before `as-of`; same value as **`feature_1_nicholai_extended`**), via **`latest_train_row_date_for_asof`**. Both models train with **`features_new`** (**`FEATURES_NEW_GROUPS`** controls active columns at import).

---

## **`run_ensemble_locked_xgb_lgb_roll_score.py` explained**

1. **Parse args** plus **`parse_known_args`** so extra tokens (blend method, portfolio weight scheme, etc.) are forwarded to the ensemble subprocess.
2. Load **index** parquet → **`trading_dates`** for **`build_roll_runs`** (window grid). Load **stock** **`prices`** for scoring dates and **`latest_train_row_date_for_asof`**.
3. For each **`(as_of, w_start, w_end)`**:
   - Run **`python ensemble_locked_xgb_lgb_features_new.py`** (or **`--ensemble-script`**) with forwarded argv plus **`--as-of`** / **`--out`** appended **last**. The old shim **`ensemble_locked_xgb_lgb_nicholai_extended.py`** still forwards argv to this module.
   - Read CSV weights; call **`score_window(weights, prices, index_df, w_start, w_end)`**.
   - Append metrics + paths to **`roll_summary`** rows.
4. Print aggregate statistics and write **`roll_summary.csv`** + **`roll_aggregate.csv`**.

**`--skip-train`** skips step 3’s subprocess and only scores files that must already exist.

**`--verbose-ensemble`** streams subprocess stdout/stderr instead of capturing them.

---

## Artifacts

Default **`--out-dir`:** **`submissions/ensemble_locked_xgb_lgb_roll/`**

| Output | Description |
|--------|-------------|
| `submission_xgb_lgb_locked_asof_<YYYYMMDD>_win<nn>.csv` | Long-only submission for that window |
| `roll_summary.csv` | One row per window: returns, `as_of`, paths |
| `roll_aggregate.csv` | Single-row aggregates (mean / std excess, etc.) |

Override paths with **`--out-dir`** and **`--summary-csv`**.

---

## Commands

**Full walk-forward train + score (defaults):**

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py
```

**Forward blender / portfolio options** (tokens **before** this script’s flags; **`--as-of` / `--out`** are appended last inside the subprocess and win on duplicates):

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py \
  --blend-method uniform_rank_pct \
  --portfolio-weight-scheme rank_exp --portfolio-exp-temperature 5
```

**Every window the same session count as the primary length** (example: eliminate the short tail by setting last = 5 and a roll-end that fits your calendar):

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py \
  --last-window-trading-days 5 --roll-end 20260424
```

**Score existing CSVs only:**

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py --skip-train
```

**Custom ensemble entrypoint:**

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py \
  --ensemble-script /path/to/other_locked_ensemble.py
```

---

## Implementation pointers

- **Imports:** **`build_roll_runs`**, **`latest_train_row_date_for_asof`** from **`run_mlp_roll_score`**, **`score_window`** / **`DATA_DIR`** from **`score_submission`**, **`_normalize_forwarded_argv`** from **`run_lgb_roll_score`**.
- **Horizon helper module:** **`features_new`** (**must align** with **`--xgb-features` / `--lgb-features`** in the subprocess = **`features_new`** from the locked wrapper).
- **Subprocess cwd:** repo **`ROOT`**, matching **`run_ensemble_uniform_locked_roll_score.py`**.

---

## Related files

| File | Role |
|------|------|
| **`ensemble_locked_xgb_lgb_features_new.py`** | Locked xgb+lgb tree hparams & **`TOP_K`**; feeds **`baseline_ensemble_uniform.py`** **`--*-features`** = **`features_new`** |
| **`ensemble_locked_xgb_lgb_nicholai_extended.py`** | Deprecated shim: forwards CLI to **`ensemble_locked_xgb_lgb_features_new.py`** |
| **`features_new.py`** | Feature panel (extended Nicholai + groups); optional **`FEATURES_NEW_GROUPS`** |
| **`run_ensemble_uniform_locked_roll_score.py`** | Same roll mechanics; **four** locked models |
| **`run_mlp_roll_score.py`** **`build_roll_runs`** | Deterministic rolling window geometry |
| **`baseline_ensemble_uniform.py`** | Fits members, blends, **`build_portfolio`** with weight schemes |
