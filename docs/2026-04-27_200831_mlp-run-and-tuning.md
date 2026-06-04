# Running `baseline_mlp.py` and tuning hyperparameters

Short guide for the MLP submission script in the repo root.

---

## How to run it

**Prerequisites:** From the repo root, with dependencies installed (`pip install -r requirements.txt`) and `data/prices.parquet` present (see `MEMORY.md` / `README.md` for data download).

**Minimal run** (uses latest date in the panel, writes CSV):

```bash
cd /path/to/ml-competition-sp26
python baseline_mlp.py --out submissions/mlp_week1.csv
python validate_submission.py submissions/mlp_week1.csv
```

**Useful options:**

| Flag | What it does |
|------|----------------|
| `--as-of YYYYMMDD` | Predict as of that date (must exist in `prices`). |
| `--out path` | Output CSV path. |
| `--prices path` | Alternate prices parquet (default `data/prices.parquet`). |
| `--top-k N` | How many names enter the portfolio before capping (default 50; must be ≥ 30). |

**See every flag:**

```bash
python baseline_mlp.py --help
```

---

## How hyperparameter tuning works in this script

**Already tuned automatically (by validation):**  
The script **sweeps** L2 strengths **`alpha`** on a grid. For each value it trains on the **tuning train** slice, scores on the **held-out validation** window (with embargo), and picks the **`alpha` with the highest mean validation rank IC** (Spearman correlation of predictions vs 5d target, averaged over days).  
Default grid if you do not pass `--alphas`: `1e-5, 3e-5, 1e-4, 3e-4, 1e-3`.

**Then:** With default `--refit-full`, it **retrains once** on the **full** pre-embargo training period using that winning `alpha` (unless the tuning window already used all training days, in which case it reuses the best sweep model).

---

## What you tune by hand (and how)

Change one family of knobs at a time; watch the printed **`val_rank_IC`** lines during the alpha sweep and the final **`n_iter_`** (if `n_iter_` always hits `--max-iter`, try raising `max_iter` or `learning-rate-init`).

| Knob | CLI | Notes |
|------|-----|--------|
| L2 grid | `--alphas` | Comma-separated, e.g. `--alphas 1e-5,1e-4,1e-3`. Wider search if IC is flat or overfits. |
| Hidden layers | `--hidden` | e.g. `128,64` (default), `256,128`, or `64` for a smaller net. Larger nets need more data / regularization. |
| Adam step budget | `--max-iter` | Default 200. Increase if loss is still improving at the end; decrease for quick experiments. |
| Initial LR | `--learning-rate-init` | Default `1e-3`. Lower if training unstable; higher can speed up but may diverge. |
| Batch size | `--batch-size` | Default 16384. Larger often fewer updates per epoch (often faster on CPU); adjust if memory or behavior is odd. |
| Tuning window length | `--max-train-days` | Default 504 (~2y of sessions). Smaller = faster sweep, more “recent” bias; `0` = use **all** training days for the sweep (slowest, most data). |
| Scaler | `--scaler standard` or `robust` | `robust` can help heavy-tailed factors; compare validation IC vs standard. |
| Internal early stopping | `--early-stopping` | Optional; costs more per epoch on big data; try if you raise `max_iter` a lot. |
| Refit on full history | `--no-refit-full` | Only for debugging; normally leave default refit **on**. |
| Reproducibility | `--random-state` | Default 42. |
| Verbose MLP logs | `--verbose` | Per-epoch sklearn output (noisy but useful). |

**Practical tuning loop**

1. Run defaults once; note **best line** in the alpha sweep and **`n_iter_`**.  
2. If `n_iter_ == max_iter` often, increase `--max-iter` (e.g. 300–500) or tweak `--learning-rate-init`.  
3. Narrow or widen `--alphas` around the best value from step 1.  
4. Try `--scaler robust` vs default and keep the better validation IC pattern.  
5. Try one `--hidden` change (e.g. wider or narrower) and re-check the sweep.  
6. For a final submission candidate, use a serious `--max-train-days` (or `0` if you can afford the time) and validate the CSV before upload.

**Important:** Validation IC here is **noisy** (especially over 10 days). For a coursework report, repeat with **different validation windows** or walk-forward splits if you need stable conclusions; the script’s split is fixed to match the XGBoost baseline layout, not a full CV grid.

---

*Added 2026-04-27 (local wall time in filename).*
