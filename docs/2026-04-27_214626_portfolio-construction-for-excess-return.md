# Portfolio construction when the goal is excess return

Official **hard** rules are only those in `README.md` §3 (universe, ≥30 names with weight &gt; 0, ≤10% per name, weights ≥ 0 and sum to 1.0±1e−4). The course does **not** mandate top-50, rank-based weights, or any specific map from model scores → weights. That logic in the starter scripts is a convenience.

There is **no** single rule that is provably best for excess return: it depends on whether model outputs behave like **calibrated expected returns** or **noisy rankings**, and on how errors behave in the tail. You choose a mapping and validate **out of sample**.

## Principles

### 1. Scores look like predicted returns (μ̂ᵢ)

A natural objective is to **maximize expected portfolio return** \(\sum_i w_i \hat{\mu}_i\) subject to submission constraints.

A simple construction:

- Use **long-only** weights → work from **non-negative** signals, e.g. \(s_i = \max(\hat{\mu}_i - b, 0)\) with a cutoff \(b\), or \(s_i = \max(\hat{\mu}_i, 0)\).
- Set **raw weights ∝ sᵢ**, **renormalize** to sum to 1, then enforce the **10% cap** and **redistribute** excess (same pattern as `build_portfolio` in the baselines).

This puts **more** weight on **larger** predicted returns, which **rank-only** weights do not do when the gaps between scores matter.

### 2. Scores are mostly ordinal (strong rank IC, weak calibration)

**Rank-based** or **equal-weight top-K** portfolios can be **more robust** than strict proportionality to raw scores, because mapping scores → weights can **amplify noise** in the top names.

### 3. Nothing is automatic

Validate on **held-out periods** (same evaluation convention as `score_submission.py` or a proper time split). Try **2–3** mapping rules with the **same** model and **same** as-of; pick what maximizes **out-of-sample** excess return (or a stable proxy, e.g. average excess over several windows).

## Practical recommendation

- **Step up from rank-weights:** map scores → weights with **proportional-to-positive-signal**, then **cap at 10%** and **redistribute**. Optionally enforce a **minimum** number of names so you always meet ≥30 without arbitrary tiny weights.
- **Tune on validation:** knobs like **how many names** get mass (not fixed at 50 unless you want that), **cutoff** \(b\), and **concentration** (e.g. softmax **temperature** or power \(s_i^\gamma\)) often matter as much as the headline rule.

## What not to claim

Live **best** excess return is not guaranteed by any construction rule—you are choosing a **deterministic map** from forecasts to a **constrained** portfolio and checking it **out of sample**.

## Related

- `README.md` §3 (constraints), §5 (return definition), `validate_submission.py`
- `score_submission.py` for realized portfolio / benchmark / excess return on a chosen `[start, end]` window
