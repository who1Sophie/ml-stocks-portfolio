# Walk-forward roll: **locked xgb+lgb+rf**, **`features_new`**, **`simplex_ic` blend**

**Captured:** **`2026-05-10`** (`2026-05-10_203500`)

## Summary

[`run_ensemble_locked_xgb_lgb_roll_score.py`](../run_ensemble_locked_xgb_lgb_roll_score.py) with **`--blend-method simplex_ic`** (forwarded to [`ensemble_locked_xgb_lgb_features_new.py`](../ensemble_locked_xgb_lgb_features_new.py) → [`baseline_ensemble_uniform.py`](../baseline_ensemble_uniform.py)). Same window geometry as the default driver: **20** windows, **5** index sessions per score window (**4** on the last), **`window_step`** **7**, **`--roll-end`** **`20260430`**. Members: **XGB + LightGBM + RandomForest**, all on **`features_new`**. Portfolio from locked script: **`rank_squared`** top-**30** with **10%** cap unless overridden.

**Aggregate (excess vs benchmark, percentage points):**

| Metric | Value |
|--------|------:|
| Mean excess | **+1.0648** |
| Std (across windows) | **3.0113** |
| Min / max excess | **-4.7588** / **+8.1375** |
| % windows excess > 0 | **55.0%** (11 / 20) |
| Mean portfolio | **+1.7513** |
| Mean benchmark | **+0.6865** |
| Portfolio min / max | **-11.6852** / **+7.7178** |
| Benchmark min / max | **-9.0946** / **+5.7434** |

**Windows:** first **`20251009 → 20251015`**, last **`20260427 → 20260430`**.

## Command

```bash
python run_ensemble_locked_xgb_lgb_roll_score.py --blend-method simplex_ic
```

If you also pass **`--as-of`** / **`--out`**, the walk-forward driver appends **per-window** **`--as-of`** and **`--out`** **after** forwarded tokens, so those override for each subprocess ([`argparse`](https://docs.python.org/3/library/argparse.html) last value wins). A single final submission path like **`submissions/3ic.csv`** is **not** produced by this driver unless you copy one window’s CSV yourself.

## How each model contributes (`simplex_ic`)

This rollout uses **`--blend-method simplex_ic`**, which [`baseline_ensemble_uniform.py`](../baseline_ensemble_uniform.py) implements as **Method 3b (simplex rank IC)**. Here is how **XGB**, **LightGBM**, and **RandomForest** feed the combined score.

### 1. Separate scorers, same features

Each model is trained on the **same** training slice and evaluated on the **same** validation (holdout) slice, using **`features_new`**. The printed lines such as **`[xgb] holdout rank IC`**, **`[lgb] holdout rank IC`**, **`[rf] holdout rank IC`** describe **each model alone** on holdout. They are **not** the blend weights.

### 2. Weights are fit on holdout to maximize blended rank IC

On validation rows, raw predictions form a matrix **`P_val`** (columns = xgb, lgb, rf). To **learn** the weights, each column is turned into **per-date cross-sectional z-scores** (within each date, across stocks). **`scipy.optimize.minimize`** with **SLSQP** searches **nonnegative** weights **`w`** with **`sum(w) = 1`** that **maximize rank IC** of **`Z @ w`** vs the target on the holdout.

**Multi-start:** A single SLSQP run **starting from uniform** `w = (1/m,…,1/m)` often **terminates in one iteration** still at uniform even when another feasible point (for example **all weight on LGB**) achieves **strictly higher** holdout rank IC. The implementation therefore runs SLSQP from **uniform**, **softened simplex corners** (near each pure-model vertex), and several **Dirichlet** random starts, then keeps the **`w`** with the best holdout IC.

```716:761:baseline_ensemble_uniform.py
    starting_points: list[np.ndarray] = [w_uniform.copy()]
    eps = 1e-6
    for j in range(m):
        w_corner = np.full(m, eps / max(m - 1, 1), dtype=float)
        w_corner[j] = 1.0 - eps
        starting_points.append(w_corner)

    rng = np.random.default_rng(42)
    for _ in range(5):
        starting_points.append(rng.dirichlet(np.ones(m)).astype(float))

    best_w = w_uniform.copy()
    best_ic = rank_ic(y, Z @ best_w, dates)
    if not np.isfinite(best_ic):
        best_ic = float("-inf")

    any_success = False
    for w0 in starting_points:
        res = minimize(
            obj,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 500, "ftol": 1e-10},
        )
        if res.success:
            any_success = True
        w = np.maximum(np.asarray(res.x, dtype=float), 0.0)
        s = float(w.sum())
        if s <= 0:
            continue
        w = w / s
        ic_try = rank_ic(y, Z @ w, dates)
        if np.isfinite(ic_try) and ic_try > best_ic:
            best_ic = ic_try
            best_w = w

    if not any_success:
        print(
            ">> warning: simplex IC: all SLSQP runs reported failure; using best IC weights found",
            flush=True,
        )
    if not np.isfinite(best_ic):
        return w_uniform
    return best_w
```

Stdout lines like **`Method 3b (simplex rank IC) holdout: … w={xgb:…, lgb:…, rf:…}`** are the **best** weights after those restarts (rounded for display). **Equal ~1/3 weights** can still occur when that blend is genuinely best on the holdout, but they are no longer an artifact of SLSQP stopping immediately from the uniform start.

### 3. Final score for the submission

For the **prediction** universe at **`as-of`**, raw scores **`X_pred`** are built for all three models. **Each column is z-scored across stocks** on that single prediction day (`_zscore_pred_matrix_cross_section`), then the **same** vector **`w`** is applied:

```1241:1244:baseline_ensemble_uniform.py
    else:
        assert simplex_w is not None
        Zp = _zscore_pred_matrix_cross_section(X_pred)
        blend = pd.Series(Zp @ simplex_w, index=score_df.index, name="blend")
```

So **per stock**, model **j** contributes **`w[j] ×`** that model’s **cross-sectional z-score** on the prediction date (not its raw prediction). Stocks are ranked by **`blend`**, then **`build_portfolio`** applies the locked scheme (**`rank_squared`**, top-30, 10% cap, etc.) unless you override from the CLI.

### 4. Walk-forward: weights can change every window

Each roll window runs the pipeline with a **new** **`--as-of`**, so **train/val boundaries change**. The simplex step is repeated, and **`w`** may **differ by window**. This document’s aggregate tables do **not** store per-window weights; keep full stdout (or extend the driver to log weights) if you need that series.

### Takeaway

Blend contribution is **linear in z-scored scores** with **nonnegative weights summing to 1**. Weights are chosen to **maximize holdout rank IC of the blend**, not to match each model’s solo IC.

## Per-window log (stdout)

| win | as_of | score interval | sessions | portfolio % | benchmark % | excess % |
|----:|-------|----------------|----------|------------:|------------:|---------:|
| 00 | 20251009 | 2025-10-09 → 2025-10-15 | 5 | -0.2106 | -1.5969 | +1.3862 |
| 01 | 20251020 | 2025-10-20 → 2025-10-24 | 5 | +6.7769 | +3.4559 | +3.3210 |
| 02 | 20251029 | 2025-10-29 → 2025-11-04 | 5 | -2.0803 | -1.7737 | -0.3066 |
| 03 | 20251107 | 2025-11-07 → 2025-11-13 | 5 | -0.0698 | +0.1303 | -0.2000 |
| 04 | 20251118 | 2025-11-18 → 2025-11-24 | 5 | -9.8227 | -5.0638 | -4.7588 |
| 05 | 20251127 | 2025-11-27 → 2025-12-03 | 5 | +0.2357 | +0.4495 | -0.2138 |
| 06 | 20251208 | 2025-12-08 → 2025-12-12 | 5 | +3.8087 | +1.0137 | +2.7950 |
| 07 | 20251217 | 2025-12-17 → 2025-12-23 | 5 | +5.1913 | +3.6488 | +1.5424 |
| 08 | 20251226 | 2025-12-26 → 2026-01-05 | 5 | +7.7178 | +3.2451 | +4.4727 |
| 09 | 20260108 | 2026-01-08 → 2026-01-14 | 5 | +6.6286 | +4.4776 | +2.1510 |
| 10 | 20260119 | 2026-01-19 → 2026-01-23 | 5 | +4.2177 | +4.3424 | -0.1247 |
| 11 | 20260128 | 2026-01-28 → 2026-02-03 | 5 | +5.0701 | -3.0674 | +8.1375 |
| 12 | 20260206 | 2026-02-06 → 2026-02-12 | 5 | +3.3922 | +3.4061 | -0.0139 |
| 13 | 20260225 | 2026-02-25 → 2026-03-03 | 5 | +1.1001 | -1.3261 | +2.4262 |
| 14 | 20260306 | 2026-03-06 → 2026-03-12 | 5 | +3.3173 | +0.6054 | +2.7120 |
| 15 | 20260317 | 2026-03-17 → 2026-03-23 | 5 | -11.6852 | -9.0946 | -2.5906 |
| 16 | 20260326 | 2026-03-26 → 2026-04-01 | 5 | -4.5697 | -0.2262 | -4.3435 |
| 17 | 20260407 | 2026-04-07 → 2026-04-13 | 5 | +4.6491 | +5.7434 | -1.0942 |
| 18 | 20260416 | 2026-04-16 → 2026-04-22 | 5 | +7.3777 | +4.1286 | +3.2491 |
| 19 | 20260427 | 2026-04-27 → 2026-04-30 | 4 | +3.9817 | +1.2322 | +2.7495 |

## Artifacts

Default **`--out-dir`:** **`submissions/ensemble_locked_xgb_lgb_rf_roll/`**

- **`submission_xgb_lgb_rf_locked_asof_<YYYYMMDD>_win<nn>.csv`** — per window  
- **`roll_summary.csv`**, **`roll_aggregate.csv`** — machine-readable roll stats  

Also logged in **`docs/experiment-runs.csv`** (row dated **2026-05-10**).

## Notes

- For a step-by-step description of **`simplex_ic`** in this setup, see **How each model contributes** above; the module docstring in **`baseline_ensemble_uniform.py`** is the broader reference.
- Compared to the **uniform** roll logged for the same stack (**mean excess ~+0.75 pp**, **65%** positive windows in `docs/experiment-runs.csv`), this run trades a higher **mean** excess for **higher variance** and fewer positive windows—worth comparing **`roll_aggregate.csv`** side by side on your machine after re-runs.
