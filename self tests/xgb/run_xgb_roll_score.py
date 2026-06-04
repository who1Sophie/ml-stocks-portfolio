#!/usr/bin/env python3
"""Train ``baseline_xgboost.py`` on rolling ``--as-of`` dates and score each portfolio with ``score_submission.py``.

Uses the **same walk-forward window layout** as ``run_mlp_roll_score.py`` / ``run_ensemble_uniform_locked_roll_score.py``
(defaults: **20** windows, **5** index sessions per window (**4** on the last), step **7**,
``--roll-end`` **20260430** unless ``--roll-end-latest``).

Each window: subprocess ``baseline_xgboost.py`` with ``--as-of`` = window **start**, fixed XGBoost
hyperparameters you pass here (or defaults from ``baseline_xgboost.py``). Train/label cutoff follows
``baseline_xgboost.py`` + the chosen ``--features-module`` (default ``features``; use
``features_orig`` for the original small feature set).

Put ``--feature-preset`` immediately after this script name if you use it (for
``features_presets``-style pipelines), e.g.::

    python run_xgb_roll_score.py --features-module features_orig --roll-end-latest \\
        --learning-rate 0.05 --max-depth 5 --n-estimators 400

First-class XGBoost flags (see ``--help``) are forwarded **after** any extra argv so they override
duplicates. Use ``--verbose-xgb`` for full subprocess output.

Extra tokens (e.g. ``--max-depth 6``) are forwarded to ``baseline_xgboost.py`` but ``--as-of`` and
``--out`` are always set by this driver.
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "submissions" / "xgb_roll"),
        help="Where to write submission CSVs (created if missing).",
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument(
        "--features-module",
        default="features",
        metavar="NAME",
        help="Forwarded to baseline_xgboost.py (e.g. features, features_orig).",
    )
    p.add_argument(
        "--feature-preset",
        choices=list_feature_presets(),
        default=None,
        metavar="NAME",
        help="Forwarded immediately after baseline_xgboost.py (same rule as direct runs).",
    )
    p.add_argument("--top-k", type=int, default=None, metavar="K")
    p.add_argument("--n-estimators", type=int, default=None, metavar="N")
    p.add_argument("--max-depth", type=int, default=None, metavar="D")
    p.add_argument("--learning-rate", type=float, default=None, metavar="LR")
    p.add_argument("--subsample", type=float, default=None, metavar="S")
    p.add_argument("--colsample-bytree", type=float, default=None, metavar="C")
    p.add_argument("--min-child-weight", type=float, default=None, metavar="MCW")
    p.add_argument("--reg-lambda", type=float, default=None, metavar="L2")
    p.add_argument("--reg-alpha", type=float, default=None, metavar="L1")
    p.add_argument("--gamma", type=float, default=None, metavar="G")
    p.add_argument("--early-stopping-rounds", type=int, default=None, metavar="ESR")
    p.add_argument("--random-state", type=int, default=None, metavar="RS")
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
        "--verbose-xgb",
        action="store_true",
        help="Print full baseline_xgboost.py argv and stream its stdout/stderr.",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only score; expect CSVs already under --out-dir.",
    )
    p.add_argument("--summary-csv", default=None, metavar="PATH")

    args, xgb_extra = p.parse_known_args()

    if args.roll_start and args.roll_end_latest:
        p.error("use at most one of --roll-start / --roll-end-latest")

    try:
        _feat = importlib.import_module(args.features_module)
        forward_h = int(_feat.FORWARD_HORIZON)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import --features-module {args.features_module!r}: {e}\n"
            "Use a module name without .py (e.g. features, features_orig)."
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
        f">> Walk-forward XGB: {args.n_windows} windows × {wd_blurb} trading days between starts "
        f"(step={args.window_step})",
        flush=True,
    )
    print(
        f"   first window {runs[0][1]} → {runs[0][2]}  |  last {runs[-1][1]} → {runs[-1][2]}",
        flush=True,
    )
    print(
        f">> Train boundary (baseline_xgboost + {args.features_module}): supervised rows date ≤ "
        f"as-of minus {forward_h} stock sessions; see train_latest_row_date in the summary CSV.",
        flush=True,
    )

    stock_days = prices["date"].to_numpy()
    rows: list[dict] = []

    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_xgb_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd: list[str] = [
                sys.executable,
                str(ROOT / "baseline_xgboost.py"),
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
            cmd.extend(xgb_extra)
            if args.top_k is not None:
                cmd.extend(["--top-k", str(args.top_k)])
            if args.n_estimators is not None:
                cmd.extend(["--n-estimators", str(args.n_estimators)])
            if args.max_depth is not None:
                cmd.extend(["--max-depth", str(args.max_depth)])
            if args.learning_rate is not None:
                cmd.extend(["--learning-rate", str(args.learning_rate)])
            if args.subsample is not None:
                cmd.extend(["--subsample", str(args.subsample)])
            if args.colsample_bytree is not None:
                cmd.extend(["--colsample-bytree", str(args.colsample_bytree)])
            if args.min_child_weight is not None:
                cmd.extend(["--min-child-weight", str(args.min_child_weight)])
            if args.reg_lambda is not None:
                cmd.extend(["--reg-lambda", str(args.reg_lambda)])
            if args.reg_alpha is not None:
                cmd.extend(["--reg-alpha", str(args.reg_alpha)])
            if args.gamma is not None:
                cmd.extend(["--gamma", str(args.gamma)])
            if args.early_stopping_rounds is not None:
                cmd.extend(["--early-stopping-rounds", str(args.early_stopping_rounds)])
            if args.random_state is not None:
                cmd.extend(["--random-state", str(args.random_state)])
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )

            if args.verbose_xgb:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> XGB {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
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
