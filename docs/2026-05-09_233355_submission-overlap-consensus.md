# Submission overlap: RF tuned, Ridge, XGBoost extended

**Written:** 2026-05-09 23:33:55  
**Updated:** 2026-05-09 23:52:46 — added `submissions/xgb_ext_top30.csv` (XGB re-run, top 30 only); refreshed overlaps.  
**Sources:** `submissions/rf_tuned.csv`, `submission_ridge.csv`, `submissions/xgb_ext_top30.csv` (primary XGB variant); `submissions/xgboost_extended.csv` (earlier 50-name XGB run, kept for comparison).  
**Context:** These were among the stronger setups for validation window 05-06–05-08; this note summarizes overlap and ideas for frequency- or consensus-weighted portfolios.

---

## Contents of each file

| File | Names (excl. header) | Weight pattern |
|------|------------------------|----------------|
| `submissions/rf_tuned.csv` | 50 | Approximately equal (~2% each) |
| `submission_ridge.csv` | 30 | **Unequal** — top names much larger (e.g. ~6.5% down to ~0.2%) |
| `submissions/xgb_ext_top30.csv` | 30 | **Unequal** — same structural idea as Ridge (~6.5% for the top name, declining to ~0.2%); concentrates like the linear model rather than the 50-name equal-weight RF sleeve |
| `submissions/xgboost_extended.csv` (legacy) | 50 | Approximately equal (~2% each) |

Ridge and **XGB top 30** are shorter, concentrated books; RF stays a long equal-weight sleeve. The legacy 50-name XGB file behaved more like RF in terms of per-name dispersion.

---

## Tickers in **all three** — current trio (vote count = 3)

With **RF + Ridge + `xgb_ext_top30.csv`**, seven stock codes appear in every portfolio:

- `002131`
- `002624`
- `300454`
- `300679`
- `301611`
- `688220`
- `688819`

**Change vs the 50-name XGB run:** when the third model was `xgboost_extended.csv`, there were **eight** names in all three portfolios. Restricting XGB to its top 30 **drops `300570` from the XGB sleeve** — it still appears in RF and Ridge, but no longer in the three-way core.

**Weights for the seven-name consensus** (RF, Ridge, XGB top 30):

| Code   | RF weight | Ridge weight | XGB top 30 |
|--------|-----------|--------------|------------|
| 002131 | 0.033725  | 0.060215     | 0.047312   |
| 002624 | 0.018039  | 0.036559     | 0.058065   |
| 300454 | 0.029804  | 0.049462     | 0.006452   |
| 300679 | 0.030588  | 0.012903     | 0.053763   |
| 301611 | 0.017255  | 0.055914     | 0.021505   |
| 688220 | 0.038431  | 0.004301     | 0.025806   |
| 688819 | 0.035294  | 0.062366     | 0.015054   |

### Legacy reference: all three with **50-name** XGB

For comparison, **RF + Ridge + `xgboost_extended.csv`** had an eight-name intersection: the seven above plus **`300570`**.

---

## Pairwise overlap snapshot (current trio)

Approximate structure after the top-30 XGB run:

- **All three:** 7 names (above).
- **Exactly two models:** 20 names — e.g. RF+Ridge only (including `300570`, `300751`, `601567`), RF+XGB top 30 only (15 names, e.g. `000062`, `002281`, `002738`, `002851`, `300390`, `300458`, `300567`, `300857`, `600208`, `603228`, `688172`, `688347`, …), Ridge+XGB top 30 only (`688615`, `688629`).
- **Single model only:** 49 names.

---

## Ways to turn “picked often” into portfolio weights

1. **Vote count** — Weight proportional to the number of models that include the name (1 / 2 / 3). Simple and does not let Ridge or XGB top 30’s larger top weights dominate by construction.

2. **Sum of weights** — For each ticker, add `weight` across the three CSVs. This incorporates Ridge and XGB concentration. **Illustrative top names** by summed weight for **RF + Ridge + XGB top 30:** `002131`, `688819`, `002624`, `300857`, `300390`, `300679`, `301611`, `002281`, `300454`, `600208`, `002851`, `300570`, `000062`, `688709`, `688220`, …

---

## Constraints and caveats

- **Submission rules** (see `MEMORY.md` and `validate_submission.py`): long-only, **≥30** names, weights sum to **1.0** (±1e-4), **≤10%** per name, universe from `data/constituents.csv`. A portfolio containing only the seven consensus names is **not** valid until you add more names and renormalize.

- **Interpretation:** “Picked most” is closer to a **meta-ensemble** (agreement across models) than a guarantee of better out-of-sample performance — models can agree on the same mistake.

- **Ridge vs XGB top 30 vs RF:** Ridge and XGB top 30 each hold 30 names with steep weight ladders, so inclusion in both short lists is a strong filter. RF’s 50 equal-weight names add breadth; names only in RF+XGB (not Ridge) are still common.

---

## Possible next step

One concrete recipe (not implemented here): higher multiplier for the **seven** consensus names, medium for two-model overlap, base for singles; then enforce the 10% cap, ensure ≥30 names, renormalize to sum 1, and run `python validate_submission.py <file>`.
