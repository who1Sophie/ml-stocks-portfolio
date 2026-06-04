# CSI500 Spring 2026 — project memory (from README)

Distilled reference. Full rules and context: `README.md`.

## What this is

- **Individual** ML project: build a model that maps historical market data → **long-only, fully invested** CSI500 portfolio weights for the *next* evaluation window.
- **Target**: **outperform CSI500** over that window; live scoring uses **excess return** `e = R_p − R_b` (§5).

## Portfolio rules (auto-checked; any failure → reject)

| Constraint | Value |
| --- | --- |
| Universe | Current CSI500 per `data/constituents.csv` |
| Min names with positive weight | **30** |
| Max per name | **0.10** |
| Weights | ≥ 0, sum **1.0 ± 1e-4** |

- Submit **CSV** (UTF-8): header `stock_code,weight`, 6-digit codes, no extra columns.
- Always run: `python validate_submission.py <file>` before Gradescope.

## Timeline (China Standard Time, UTC+8)

| When | What |
| --- | --- |
| 2026-04-21 | Launch; data snapshot available |
| **2026-05-03 23:59** | **Submission 1** (Gradescope) |
| 2026-05-06 — 05-08 | Live eval 1 (3 trading days) |
| **2026-05-10 23:59** | **Submission 2** (Gradescope) |
| 2026-05-11 — 05-15 | Live eval 2 (5 trading days) |
| TBD | Report + final results |

- May 1–5, 2026: A-share holiday (affects week-1 start on Wed May 6).

## Grading (approximate)

| Part | Weight | Notes |
| --- | --- | --- |
| Report | 40% | Method, experiments, results |
| Self-test | 25% | Train/val/**test** split; no leakage; beat baseline; sound methodology |
| Live 1 | 5% | Rank on excess return (3 days) |
| Live 2 | 30% | Rank on excess return (5 days) |

- Rank-to-score mapping for live evals TBD before first window.
- IR / max DD / turnover: context only, not graded.

## Methods & data (integrity)

- **OK**: Any ML/stats model **trained from scratch**; public data with timestamp **≤ submission deadline**.
- **Not OK**: Pretrained models (incl. foundation TS / fin LLMs / pretrained embeddings); **LLM for stock picks** (coding/brainstorm OK); non-public or unlicensed data; look-ahead; **sharing** code/portfolios with other students.
- Repro: submit **all training + portfolio code**, install/run **README**, seeds/config; staff must be able to reproduce submitted portfolios (report penalty if not).

## Data (local layout)

- `data/constituents.csv` — current members (note: **effective universe is often 499** — one name omitted if unstable in akshare).
- `data/prices.parquet` — OHLCV per stock; `close` is **forward-adjusted**; `turnover` is fraction in [0,1]; `pct_change` in **percent**.
- `data/index.parquet` — benchmark **000905**.
- Re-download / `--update` before each submission deadline for fresh bars and constituents.

## Pipeline quick reference

```bash
pip install -r requirements.txt
python download_data.py --start 20250101 --end 20260421   # first time (~10 min)
python baseline_xgboost.py --out submissions/week1.csv
python validate_submission.py submissions/week1.csv
# Later:  python download_data.py --update --end YYYYMMDD
```

## Scoring idea (self-test / TA tools)

- Entry/exit from forward-adjusted closes per README §5; suspensions / full-window delists → zero contribution for that name’s return.

## Top pitfalls (from README)

- **Look-ahead leakage** — align future targets to past features with correct offsets.
- **Halts / limit locks** — heavy weight on recently halted names can hurt realized performance.
- **IC noise** — baseline validation rank IC is unstable; use **CV across windows** in self-test.

## Experiment documentation

- **Run log (hyperparameters + results)**: **`docs/experiment-runs.csv`**. Each **column** is one hyperparameter or training knob; the **last** column is **`results`**. Each **row** is one finished run—**append** a new row when a run completes (do not rename the file). If `results` contains commas, wrap the cell in double quotes in the CSV.
- **Location**: all experiment write-ups go under **`docs/`**.
- **Content**: each doc summarizes **recent changes and results** (what you tried, metrics, decisions) when you or the assistant is asked to create one.
- **Filenames**: each file name **starts with a full date + time** (plain directory sort = chronological). **Always** use: year, month, and day in `YYYY-MM-DD`, plus **wall-clock time to the second** as `_HHmmss` in 24h form (state timezone in the body if it matters for readers).
  - **Form:** `YYYY-MM-DD_HHmmss_<kebab-slug>.md` (underscores separate the date, the 6-digit time, and the slug; hyphens only inside the date and inside the kebab-slug).
  - **Examples:** `2026-04-23_100000_ml-methods-stock-market.md`, `2026-04-23_153045_baseline-refresh.md`, `2026-04-23_174124_python-scripts.md`.
  - **Do not** use date-only filenames, 4-digit times only, or compact `20260423` / `20260423-174124` prefixes. Pad to **six** digits for time: `100000` = 10:00:00, `153045` = 15:30:45.
- The assistant should follow this convention when creating new experiment docs.

### Standard run write-up (Markdown)

For **terminal-captured** or **walk-forward / multi-window** runs, use a single Markdown file under `docs/` as the **primary narrative** (CSV logs like `experiment-runs.csv` remain for tabular knobs).

**Reference example:** `docs/2026-05-04_150000_mlp-roll-walkforward-fixed-hparams.md`.

Each such doc should normally include, in order:

1. **Title** — model / experiment one-liner.
2. **Command** — copy-pasteable shell block (`python ...` with flags).
3. **Implicit defaults** — anything not on the command line but essential (e.g. feature module, window geometry, whether `--no-hparam-sweep` is injected).
4. **Run log excerpt** — optional fenced block for the script’s banner lines (walk-forward summary, leakage / methodology reminders).
5. **Per-window results** — at least one Markdown **table** (window index, as-of, score dates, returns in **percentage points**, excess vs benchmark). Include **train-label cutoff** and **artifact paths** when the run produces per-window CSVs.
6. **Aggregates** — mean / std / min / max for excess (and portfolio/benchmark if printed).
7. **Outputs** — paths to `roll_summary.csv`, `roll_aggregate.csv`, submissions dir, etc. (repo-relative where possible).
8. **Footer** — e.g. “Source: user-captured terminal output” or script name.

Match the same **naming rule** as other experiment docs: `YYYY-MM-DD_HHmmss_<kebab-slug>.md`.

---

*Last aligned with repository README. If rules change on LMS, update both README and this file.*
