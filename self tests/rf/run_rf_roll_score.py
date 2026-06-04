#!/usr/bin/env python3
"""Train ``baseline_randomforest.py`` on rolling ``--as-of`` dates and score each portfolio with ``score_submission.py``.

Uses the **same walk-forward window layout** as ``run_mlp_roll_score.py`` / ``run_ensemble_uniform_locked_roll_score.py``
(defaults: **20** windows, **5** index sessions per window (**4** on the last), step **7**, ``--roll-end``
**20260430** unless ``--roll-end-latest``).

**Default forest hyperparameters** match the tuned row in ``docs/random-forest-experiment-runs.csv``
(``n_estimators=600``, ``max_depth=12``, ``min_samples_leaf=20``) plus ``baseline_randomforest.py``
defaults for the rest (``min_samples_split=2``, ``max_features=sqrt``, ``max_samples=0.8``,
bootstrap on, ``n_jobs=-1``).

Each window: subprocess ``baseline_randomforest.py`` with ``--as-of`` = window **start**. By
default this driver passes ``--cv-folds 0`` so each window uses a **single tail holdout** to pick
the best grid cell (when you pass comma grids); with **single-value** ``--n-estimators``,
``--max-depth``, ``--min-samples-leaf`` there is **one** trial per window — no inner fold CV.
Use ``--cv-folds 8`` for time-series CV **inside** every window (slow over 20 windows).

Put ``--feature-preset`` immediately after ``baseline_randomforest.py`` in the subprocess when set
(same rule as direct runs).

Example::

    python run_rf_roll_score.py --features-module features_1 --roll-end-latest

Extra tokens are forwarded to ``baseline_randomforest.py`` but ``--as-of`` and ``--out`` are always
set by this driver.
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

from feature_2 import list_feature_presets
from run_mlp_roll_score import build_roll_runs, latest_train_row_date_for_asof
from score_submission import DATA_DIR, score_window

ROOT = Path(__file__).resolve().parent

# Defaults aligned with docs/random-forest-experiment-runs.csv (best trial) + baseline_randomforest.py
DEFAULT_N_ESTIMATORS = "600"
DEFAULT_MAX_DEPTH = "12"
DEFAULT_MIN_SAMPLES_LEAF = "20"
DEFAULT_MIN_SAMPLES_SPLIT = 2
DEFAULT_MAX_FEATURES = "sqrt"
DEFAULT_MAX_SAMPLES = 0.8


def _normalize_forwarded_argv(argv: list[str]) -> list[str]:
    out: list[str] = []
    for tok in argv:
        if tok.startswith("--") and len(tok) > 2 and not tok.startswith("---"):
            if "=" in tok:
                opt, val = tok.split("=", 1)
                body = opt[2:]
                if "_" in body:
                    opt = "--" + body.replace("_", "-")
                out.append(f"{opt}={val}")
            else:
                body = tok[2:]
                if "_" in body:
                    tok = "--" + body.replace("_", "-")
                out.append(tok)
        else:
            out.append(tok)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "submissions" / "rf_roll"),
        help="Where to write submission CSVs (created if missing).",
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument(
        "--features-module",
        default="features_1",
        metavar="NAME",
        help="Forwarded to baseline_randomforest.py.",
    )
    p.add_argument(
        "--feature-preset",
        choices=list_feature_presets(),
        default=None,
        metavar="NAME",
        help="Forwarded immediately after baseline_randomforest.py (presets rule).",
    )
    p.add_argument("--top-k", type=int, default=None, metavar="K")
    p.add_argument(
        "--n-estimators",
        type=str,
        default=DEFAULT_N_ESTIMATORS,
        metavar="N[,N,...]",
        help=f"Forwarded to baseline_randomforest (default: {DEFAULT_N_ESTIMATORS} from RF experiment CSV).",
    )
    p.add_argument(
        "--max-depth",
        type=str,
        default=DEFAULT_MAX_DEPTH,
        metavar="D|none[,...]",
        help=f"Forwarded (default: {DEFAULT_MAX_DEPTH}).",
    )
    p.add_argument(
        "--min-samples-leaf",
        type=str,
        default=DEFAULT_MIN_SAMPLES_LEAF,
        metavar="INT[,INT,...]",
        help=f"Forwarded (default: {DEFAULT_MIN_SAMPLES_LEAF}).",
    )
    p.add_argument(
        "--min-samples-split",
        type=int,
        default=DEFAULT_MIN_SAMPLES_SPLIT,
        metavar="M",
        help=f"Forwarded (default: {DEFAULT_MIN_SAMPLES_SPLIT}).",
    )
    p.add_argument(
        "--max-features",
        type=str,
        default=DEFAULT_MAX_FEATURES,
        metavar="sqrt|log2|float",
        help=f"Forwarded (default: {DEFAULT_MAX_FEATURES}).",
    )
    p.add_argument(
        "--max-samples",
        type=float,
        default=DEFAULT_MAX_SAMPLES,
        metavar="F",
        help=f"Forwarded when bootstrap (default: {DEFAULT_MAX_SAMPLES}).",
    )
    p.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Forwarded to baseline_randomforest.py.",
    )
    p.add_argument("--n-jobs", type=int, default=None, metavar="J")
    p.add_argument("--random-state", type=int, default=None, metavar="RS")
    p.add_argument("--val-days", type=int, default=None, metavar="D")
    p.add_argument("--embargo-days", type=int, default=None, metavar="D")
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        metavar="K",
        help=(
            "Forwarded (default: 0 = single holdout / one grid trial per window when grid size 1). "
            "Use 8 for in-window time-series CV."
        ),
    )
    p.add_argument(
        "--verbose-folds",
        action="store_true",
        help="Forwarded to baseline_randomforest.py.",
    )
    p.add_argument(
        "--n-windows",
        type=int,
        default=20,
        metavar="N",
        help="Number of evaluation windows (default: 20).",
    )
    p.add_argument(
        "--window-trading-days",
        type=int,
        default=5,
        metavar="D",
        help="Score-window length for windows 0..N-2 in **index** sessions (default: 5).",
    )
    p.add_argument(
        "--last-window-trading-days",
        type=int,
        default=4,
        metavar="D_LAST",
        help=(
            "Length of the **last** score window only (default: 4 for 2026-04-27–04-30 vs Labour Day). "
            "Set equal to --window-trading-days for uniform-length windows."
        ),
    )
    p.add_argument(
        "--window-step",
        type=int,
        default=7,
        metavar="S",
        help="Index trading sessions between window **starts** (default: 7).",
    )
    p.add_argument("--roll-start", default=None, metavar="YYYYMMDD")
    p.add_argument(
        "--roll-end",
        default="20260430",
        metavar="YYYYMMDD",
        help="Last window end on index calendar (default 20260430). Ignored if --roll-start set.",
    )
    p.add_argument(
        "--roll-end-latest",
        action="store_true",
        help="Anchor last window to last index date (overrides default --roll-end).",
    )
    p.add_argument(
        "--verbose-rf",
        action="store_true",
        help="Print full baseline_randomforest.py argv and stream its stdout/stderr.",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only score; expect CSVs already under --out-dir.",
    )
    p.add_argument("--summary-csv", default=None, metavar="PATH")

    args, rf_extra = p.parse_known_args()

    if args.roll_start and args.roll_end_latest:
        p.error("use at most one of --roll-start / --roll-end-latest")

    try:
        _feat = importlib.import_module(args.features_module)
        forward_h = int(_feat.FORWARD_HORIZON)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import --features-module {args.features_module!r}: {e}\n"
            "Use a module name without .py (e.g. features_1, features)."
        ) from e

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prices = pd.read_parquet(args.prices)
    prices["date"] = pd.to_datetime(prices["date"])
    index_df = pd.read_parquet(args.index)
    index_df["date"] = pd.to_datetime(index_df["date"])
    trading_dates = index_df["date"].unique()

    if args.roll_start:
        roll_start = pd.Timestamp(args.roll_start)
        roll_end = None
    elif args.roll_end_latest:
        roll_start = None
        roll_end = None
    else:
        roll_start = None
        roll_end = pd.Timestamp(args.roll_end)

    runs = build_roll_runs(
        trading_dates,
        n_windows=args.n_windows,
        window_trading_days=args.window_trading_days,
        window_step=args.window_step,
        roll_start=roll_start,
        roll_end=roll_end,
        last_window_trading_days=args.last_window_trading_days,
    )

    summary_path = Path(args.summary_csv) if args.summary_csv else out_dir / "roll_summary.csv"

    if args.last_window_trading_days == args.window_trading_days:
        wd_blurb = f"{args.window_trading_days}"
    else:
        wd_blurb = (
            f"{args.window_trading_days} (last window {args.last_window_trading_days}; "
            f"see build_roll_runs last_window_trading_days)"
        )
    print(
        f">> Walk-forward random forest: {args.n_windows} windows × {wd_blurb} trading days between starts "
        f"(step={args.window_step}); "
        f"cv-folds={args.cv_folds}; trees n={args.n_estimators} depth={args.max_depth} leaf={args.min_samples_leaf}",
        flush=True,
    )
    print(
        f"   first window {runs[0][1]} → {runs[0][2]}  |  last {runs[-1][1]} → {runs[-1][2]}",
        flush=True,
    )
    print(
        f">> Train boundary (baseline_randomforest + {args.features_module}): supervised rows date ≤ "
        f"as-of minus {forward_h} stock sessions; see train_latest_row_date in the summary CSV.",
        flush=True,
    )

    stock_days = prices["date"].to_numpy()
    rows: list[dict] = []

    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_rf_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd: list[str] = [
                sys.executable,
                str(ROOT / "baseline_randomforest.py"),
            ]
            if args.feature_preset is not None:
                cmd.extend(["--feature-preset", args.feature_preset])
            cmd.extend(
                [
                    "--features-module",
                    args.features_module,
                    "--prices",
                    args.prices,
                    "--index",
                    args.index,
                ]
            )
            cmd.extend(_normalize_forwarded_argv(rf_extra))
            if args.top_k is not None:
                cmd.extend(["--top-k", str(args.top_k)])
            cmd.extend(["--n-estimators", args.n_estimators])
            cmd.extend(["--max-depth", args.max_depth])
            cmd.extend(["--min-samples-leaf", args.min_samples_leaf])
            cmd.extend(["--min-samples-split", str(args.min_samples_split)])
            cmd.extend(["--max-features", args.max_features])
            cmd.extend(["--max-samples", str(args.max_samples)])
            if args.no_bootstrap:
                cmd.append("--no-bootstrap")
            if args.n_jobs is not None:
                cmd.extend(["--n-jobs", str(args.n_jobs)])
            if args.random_state is not None:
                cmd.extend(["--random-state", str(args.random_state)])
            if args.val_days is not None:
                cmd.extend(["--val-days", str(args.val_days)])
            if args.embargo_days is not None:
                cmd.extend(["--embargo-days", str(args.embargo_days)])
            cmd.extend(["--cv-folds", str(args.cv_folds)])
            if args.verbose_folds:
                cmd.append("--verbose-folds")
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )

            if args.verbose_rf:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> RF {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
                    flush=True,
                )
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    if proc.stdout:
                        print(proc.stdout, end="", flush=True)
                    if proc.stderr:
                        print(proc.stderr, end="", file=sys.stderr, flush=True)
                    proc.check_returncode()
        elif not sub_path.is_file():
            raise FileNotFoundError(f"--skip-train but missing {sub_path}")

        sub = pd.read_csv(sub_path, dtype={"stock_code": str})
        sub["stock_code"] = sub["stock_code"].str.zfill(6)
        weights = sub.set_index("stock_code")["weight"].astype(float)

        start = pd.Timestamp(w_start)
        end = pd.Timestamp(w_end)
        r = score_window(weights, prices, index_df, start, end)
        train_cut = latest_train_row_date_for_asof(as_of, stock_days, forward_h)
        rows.append(
            {
                "window_ix": i,
                "as_of": as_of,
                "train_latest_row_date": train_cut,
                "window": f"{w_start}-{w_end}",
                "trading_days": r["trading_days"],
                "portfolio_return_pct": round(r["portfolio_return"] * 100, 4),
                "benchmark_return_pct": round(r["benchmark_return"] * 100, 4),
                "excess_return_pct": round(r["excess_return"] * 100, 4),
                "submission": str(sub_path),
            }
        )

        print(
            f"\n[win {i:02d} as_of {as_of}] {r['start']} → {r['end']}  ({r['trading_days']} sessions)\n"
            f"  portfolio : {r['portfolio_return'] * 100:+.4f}%\n"
            f"  benchmark : {r['benchmark_return'] * 100:+.4f}%\n"
            f"  excess    : {r['excess_return'] * 100:+.4f}%",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    excess = summary["excess_return_pct"].astype(float)
    port = summary["portfolio_return_pct"].astype(float)
    bmk = summary["benchmark_return_pct"].astype(float)
    n_win = len(excess)
    n_pos = int((excess > 0).sum())
    pct_pos = 100.0 * n_pos / n_win if n_win else float("nan")

    print("\n--- aggregate excess vs benchmark (% points) ---", flush=True)
    print(
        f"  mean={excess.mean():+.4f}  std={excess.std(ddof=1):.4f}  "
        f"min={excess.min():+.4f}  max={excess.max():+.4f}",
        flush=True,
    )
    print(
        f"  % windows with excess > 0: {pct_pos:.1f}% ({n_pos} / {n_win})",
        flush=True,
    )
    print("\n--- aggregate portfolio / benchmark (% points) ---", flush=True)
    print(
        f"  portfolio: mean={port.mean():+.4f}  min={port.min():+.4f}  max={port.max():+.4f}",
        flush=True,
    )
    print(
        f"  benchmark: mean={bmk.mean():+.4f}  min={bmk.min():+.4f}  max={bmk.max():+.4f}",
        flush=True,
    )
    print("\n--- per-window summary ---\n", summary.to_string(index=False), sep="", flush=True)

    summary.to_csv(summary_path, index=False)
    print(f"\nWrote {summary_path}", flush=True)

    agg_path = out_dir / "roll_aggregate.csv"
    std_val = float(excess.std(ddof=1)) if n_win > 1 else None
    pd.DataFrame(
        [
            {
                "n_windows": n_win,
                "excess_mean_pp": round(float(excess.mean()), 4),
                "excess_std_pp": round(std_val, 4) if std_val is not None else None,
                "excess_min_pp": round(float(excess.min()), 4),
                "excess_max_pp": round(float(excess.max()), 4),
                "pct_windows_positive_excess": round(pct_pos, 2),
                "portfolio_mean_pp": round(float(port.mean()), 4),
                "portfolio_min_pp": round(float(port.min()), 4),
                "portfolio_max_pp": round(float(port.max()), 4),
                "benchmark_mean_pp": round(float(bmk.mean()), 4),
                "benchmark_min_pp": round(float(bmk.min()), 4),
                "benchmark_max_pp": round(float(bmk.max()), 4),
            }
        ]
    ).to_csv(agg_path, index=False)
    print(f"Wrote {agg_path}", flush=True)


if __name__ == "__main__":
    main()
