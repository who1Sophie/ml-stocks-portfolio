#!/usr/bin/env python3
"""Walk-forward driver for ``ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py``.

Defaults for this driver: **20** windows, **5** index sessions per score window (Mon–Fri style),
except the **last** window uses **4** sessions anchored to ``--roll-end`` **20260430**
(2026-04-27→04-30; Labour Day week shortens the final window in the CSI index calendar).
``window_step`` remains **7** (index sessions between window starts). Override with CLI flags if needed.
``--roll-end-latest`` ignores the default anchor date.

Each window subprocesses the locked ensemble wrapper with ``--as-of`` = window **start** and a
unique ``--out`` under ``--out-dir``. After training, scores the CSV with ``score_window`` (same
logic as ``score_submission.py``).

Hyperparameters and feature module are **fixed inside** the ensemble script (xgb/lgb/rf/lin on
``feature_1_nicholai_extended``). Pass through optional CLI tokens **before** this driver's flags
to override blend method or other ``baseline_ensemble_uniform`` flags accepted by the wrapper, e.g.::

    python run_ensemble_uniform_locked_roll_score.py \\
        --blend-method uniform_rank_pct \\
        --roll-end-latest

``--as-of`` and ``--out`` for each window are **always** appended last so they win over duplicates
in forwarded argv.

The train/label horizon follows ``feature_1_nicholai_extended.FORWARD_HORIZON`` (5 sessions).
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

from run_lgb_roll_score import _normalize_forwarded_argv
from run_mlp_roll_score import build_roll_runs, latest_train_row_date_for_asof
from score_submission import DATA_DIR, score_window

ROOT = Path(__file__).resolve().parent

DEFAULT_ENSEMBLE_SCRIPT = ROOT / "ensemble_uniform_locked_roll_xgb_lgb_rf_lin_nicholai_extended.py"
FEATURE_MODULE_FOR_HORIZON = "feature_1_nicholai_extended"


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--ensemble-script",
        default=str(DEFAULT_ENSEMBLE_SCRIPT),
        metavar="PATH",
        help="Locked ensemble entrypoint (default: repo wrapper for xgb+lgb+rf+lin Nicholai extended).",
    )
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "submissions" / "ensemble_locked_roll"),
        help="Directory for per-window submission CSVs (created if missing).",
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument("--n-windows", type=int, default=20, metavar="N")
    p.add_argument(
        "--window-trading-days",
        type=int,
        default=5,
        metavar="D",
        help="Score-window length for all but the final window (default: 5).",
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
    p.add_argument("--window-step", type=int, default=7, metavar="S")
    p.add_argument("--roll-start", default=None, metavar="YYYYMMDD")
    p.add_argument(
        "--roll-end",
        default="20260430",
        metavar="YYYYMMDD",
        help="Last window **end** on index calendar (default 20260430). Ignored if --roll-start set.",
    )
    p.add_argument(
        "--roll-end-latest",
        action="store_true",
        help="Anchor last window to last index date (overrides default --roll-end).",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only score; expect CSVs already under --out-dir.",
    )
    p.add_argument("--summary-csv", default=None, metavar="PATH")
    p.add_argument(
        "--verbose-ensemble",
        action="store_true",
        help="Print full subprocess argv and stream ensemble stdout/stderr.",
    )

    args, ensemble_extra = p.parse_known_args()

    if args.roll_start and args.roll_end_latest:
        p.error("use at most one of --roll-start / --roll-end-latest")

    try:
        _feat = importlib.import_module(FEATURE_MODULE_FOR_HORIZON)
        forward_h = int(_feat.FORWARD_HORIZON)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import {FEATURE_MODULE_FOR_HORIZON!r} for FORWARD_HORIZON: {e}"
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
    ens_path = Path(args.ensemble_script)
    if not ens_path.is_file():
        raise FileNotFoundError(f"--ensemble-script not found: {ens_path}")

    if args.last_window_trading_days == args.window_trading_days:
        wd_blurb = f"{args.window_trading_days}"
    else:
        wd_blurb = (
            f"{args.window_trading_days} (last window {args.last_window_trading_days}; "
            f"see build_roll_runs last_window_trading_days)"
        )
    print(
        f">> Walk-forward ensemble (locked xgb+lgb+rf+lin, {FEATURE_MODULE_FOR_HORIZON}): "
        f"{args.n_windows} windows × {wd_blurb} trading days between starts (step={args.window_step})",
        flush=True,
    )
    print(
        f"   first window {runs[0][1]} → {runs[0][2]}  |  last {runs[-1][1]} → {runs[-1][2]}",
        flush=True,
    )
    print(
        f">> Train boundary: supervised rows date ≤ as-of minus {forward_h} stock sessions; "
        f"see train_latest_row_date in the summary CSV.",
        flush=True,
    )
    print(f">> Subprocess: {ens_path.name}", flush=True)

    stock_days = prices["date"].to_numpy()
    rows: list[dict] = []
    extra = _normalize_forwarded_argv(ensemble_extra)

    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_ensemble_locked_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd: list[str] = [
                sys.executable,
                str(ens_path.resolve()),
            ]
            cmd.extend(extra)
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )

            if args.verbose_ensemble:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> Ensemble {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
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
