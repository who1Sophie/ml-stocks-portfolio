# Training toward the best model — roadmap

**Timezone for timestamps in this note:** China Standard Time (CST, UTC+8), matching competition deadlines in `README.md`.

## What “best” means here

- **Live grading (35% combined):** Rankings by **excess return** \(e = R_p - R_b\) over fixed windows after each submission (README §5–6).
- **Self-test (25%):** You must use a **train / validation / test** split with **no leakage**, sound methodology, and **test performance above the provided baseline** (README §6; `MEMORY.md`).
- **Report (40%):** Method, experiments, and reproducibility matter; staff must rerun your pipeline and match submitted portfolios (README §10).

Optimizing only the baseline’s single validation rank IC is **not** enough: it is **noisy** and can swing with the calendar window (README “Caveats & tips”; `MEMORY.md`). Treat IC as a **diagnostic**, not the sole objective.

## Recommended workflow

### 1. Lock in data and universe

- Before each deadline, refresh data: `python download_data.py --update --end YYYYMMDD` (README; `MEMORY.md` pipeline).
- Know your universe: **`data/constituents.csv`** (often **499** names). Every submitted code must appear there.

### 2. Define splits for self-test (required for grading narrative)

- **Training:** past history used to fit models.
- **Validation:** used for **hyperparameter choices and early stopping** only — tune here, not on test.
- **Test:** **one or more fully held-out periods**; report metrics here **once** after choices are frozen. No peeking at test to change knobs.
- Preserve **time order** and enforce the same **label/feature alignment** as the baseline (5-day forward target ↔ embargo between train and val if you reuse that pattern). README §5 and `MEMORY.md` emphasize **look-ahead** as the main failure mode.

### 3. Evaluate models with rolling or expanding CV (not one val slice)

- Run **multiple validation windows** (e.g. rolling origin or blocked CV) and aggregate metrics (mean / std of rank IC, or correlation-based scores).
- Optionally align with the course **scoring convention**: use `score_submission.py` on **historical** windows where you have prices + index, to relate model rankings to **realized excess return** (tooling in repo; not a substitute for a clean ML test split).

### 4. Improve the model (allowed directions)

- **Features:** extend `features.py` (fundamentals, industry, alternative public data with timestamp ≤ deadline — README §7).
- **Model:** any approach **trained from scratch** (GBDT, linear, shallow/deep nets). **No pretrained** financial/TS/LLM predictors; no LLM-generated picks (README §7).
- **Portfolio mapping:** baseline uses top‑K + rank weights + 10% cap (`baseline_xgboost.py`). You may change how scores → weights as long as constraints pass `validate_submission.py`.

### 5. Tune and record experiments

- After each meaningful run, **append one row** to **`docs/experiment-runs.csv`**: knobs in columns, free-text **`results`** last column (val metrics, submission path, notes). See `MEMORY.md` “Experiment documentation”.
- Fix **random seeds** in config and document them for reproducibility (README §10).

### 6. Choose the model you will ship

- Prefer models that do well on **aggregated validation / CV** and on a **final test** period, not on a single lucky val IC.
- Before Gradescope: `python validate_submission.py <file> --constituents data/constituents.csv`.

### 7. Deadlines (CST)

| When | What |
| --- | --- |
| **2026-05-03 23:59** | Submission 1 |
| 2026-05-06 — 05-08 | Live eval 1 (3 days) |
| **2026-05-10 23:59** | Submission 2 |
| 2026-05-11 — 05-15 | Live eval 2 (5 days) |

Re-download data before each submission (`MEMORY.md`).

## Practical next steps (concrete order)

1. Refresh or confirm data through the date you care about (`--update`).
2. Implement **walk-forward or rolling CV** around your current `baseline_xgboost.py` training logic (or a new trainer), keeping leakage checks explicit.
3. Run a **small grid or staged search** on XGBoost hyperparameters (and/or try additional models), logging every run in **`experiment-runs.csv`**.
4. Add or iterate **features** if CV shows limited headroom from tuning alone.
5. Hold out a **final test** window; freeze the winner; generate **`submissions/*.csv`**; validate; keep code + seeds so the report’s “reproduce” section is honest.

## Pitfalls to keep visible

- Look-ahead in targets, features, or universe membership (`MEMORY.md`, README §5).
- **IC chasing** on one validation window instead of multi-window stability.
- Illiquid / halted names: large weights can map poorly to realized returns (README caveats).
- Forgetting to **update constituents and prices** before the live submission dates.

---

*Derived from `MEMORY.md` and `README.md` as of this note’s date.*
