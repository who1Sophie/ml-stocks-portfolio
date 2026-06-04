# How to run the Python scripts

Scripts live at the repo root. Typical order: install deps → download data → baseline → validate → (optional) score.

## 0. Dependencies (once per environment)

```bash
pip install -r requirements.txt
```

## 1. Download data

Run before training or scoring. Writes `data/constituents.csv`, `data/prices.parquet`, and `data/index.parquet`.

**Full history** (slow; many API calls):

```bash
python download_data.py --start 20250101 --end 20260421
```

**Incremental update** (appends after the latest date already in `data/prices.parquet`):

```bash
python download_data.py --update --end 20260510
```

**Flags:**

| Flag | Meaning |
| --- | --- |
| `--start YYYYMMDD` | Start date (ignored if `--update`) |
| `--end YYYYMMDD` | End date |
| `--update` | Resume from max date in existing `prices.parquet` |
| `--sleep SECONDS` | Delay between stock requests (default `0.1`) |

## 2. Baseline model → submission CSV

```bash
python baseline_xgboost.py --out submissions/week1.csv
```

**Flags:**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--prices` | `data/prices.parquet` | Price panel path |
| `--as-of` | latest date in data | Prediction date `YYYYMMDD` |
| `--top-k` | `50` | Number of top names by score |
| `--out` | `submission.csv` | Output CSV path |

## 3. Validate a submission

Run before uploading to Gradescope.

```bash
python validate_submission.py submissions/week1.csv
```

**Optional:** universe check against a constituents file:

```bash
python validate_submission.py submissions/week1.csv --constituents data/constituents.csv
```

Exits with code `1` if any rule fails.

## 4. Score a submission (optional)

Backtest-style excess return vs CSI500 for one window. Requires local `data/prices.parquet` and `data/index.parquet` covering the dates.

```bash
python score_submission.py submissions/week1.csv --start 20260506 --end 20260508
```

**Flags:**

| Flag | Meaning |
| --- | --- |
| `submission` | Path to CSV (positional) |
| `--start` | Window start `YYYYMMDD` (required) |
| `--end` | Window end `YYYYMMDD` (required) |
| `--prices` | Default `data/prices.parquet` |
| `--index` | Default `data/index.parquet` |

## Not a CLI

- **`features.py`** — library used by `baseline_xgboost.py`; import it from other code, do not run as `python features.py`.

## Pipeline summary

```text
pip install -r requirements.txt
    → python download_data.py …
    → python baseline_xgboost.py --out …
    → python validate_submission.py …
    → (optional) python score_submission.py … --start … --end …
```
