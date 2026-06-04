#!/usr/bin/env python3
"""Train ``baseline_ridge.py`` on rolling ``--as-of`` dates and score each portfolio with ``score_submission.py``.

Uses the **same walk-forward window layout** as ``run_mlp_roll_score.py`` / ``run_ensemble_uniform_locked_roll_score.py``
(defaults: **20** windows, **5** index sessions per window (**4** on the last), step **7**, ``--roll-end``
**20260430** unless ``--roll-end-latest``).

Each window: subprocess ``baseline_ridge.py`` with ``--as-of`` = window **start**, plus Ridge /
ElasticNet / Huber knobs you pass here. By default this driver passes ``--cv-folds 0`` so each
window does a **single tail holdout** for the α grid (no multi-fold CV inside the window). Use
``--cv-folds 8`` if you want time-series CV **per** window (much slower across 20 windows).

Example (fixed elasticnet; one holdout per window):

``python run_linear_roll_score.py --features-module features_1 --estimator elasticnet --scaler robust --alphas 0.001 --l1-ratios 0.5 --roll-end-latest``

Put ``--feature-preset`` **before** ``baseline_ridge.py`` only if that script gains preset support;
this driver does not inject it today.

Extra tokens are forwarded to ``baseline_ridge.py`` but ``--as-of`` and ``--out`` are always set
by this driver.
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

from run_mlp_roll_score import build_roll_runs, latest_train_row_date_for_asof
from score_submission import DATA_DIR, score_window

ROOT = Path(__file__).resolve().parent


def _normalize_forwarded_argv(argv: list[str]) -> list[str]:
    """Map ``--snake_case`` to ``--kebab-case`` for ``baseline_ridge``-style flags."""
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
        default=str(ROOT / "submissions" / "linear_roll"),
        help="Where to write submission CSVs (created if missing).",
    )
    p.add_argument("--prices", default=str(DATA_DIR / "prices.parquet"))
    p.add_argument("--index", default=str(DATA_DIR / "index.parquet"))
    p.add_argument(
        "--features-module",
        default="features_1",
        metavar="NAME",
        help="Forwarded to baseline_ridge.py (e.g. features_1, feature_1_nicholai_extended).",
    )
    p.add_argument("--top-k", type=int, default=None, metavar="K")
    p.add_argument(
        "--estimator",
        choices=("ridge", "elasticnet", "huber"),
        default=None,
        help="Forwarded to baseline_ridge.py (omit for script default: ridge).",
    )
    p.add_argument(
        "--scaler",
        choices=("standard", "robust"),
        default=None,
        help="Forwarded to baseline_ridge.py (omit for script default: standard).",
    )
    p.add_argument(
        "--alphas",
        default=None,
        help="Comma-separated α grid (or single α) forwarded to baseline_ridge.py.",
    )
    p.add_argument("--l1-ratios", default=None, help="ElasticNet: forwarded to baseline_ridge.py.")
    p.add_argument("--huber-epsilon", default=None, help="Huber ε grid; forwarded to baseline_ridge.py.")
    p.add_argument("--recency-half-life", type=float, default=None, help="Forwarded when set (not 0).")
    p.add_argument("--val-days", type=int, default=None, metavar="D")
    p.add_argument("--embargo-days", type=int, default=None, metavar="D")
    p.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        metavar="K",
        help=(
            "Forwarded to baseline_ridge.py (default: 0 = single holdout grid per window, no fold CV). "
            "Use 8 for multi-fold CV inside each window."
        ),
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
        "--verbose-linear",
        action="store_true",
        help="Print full baseline_ridge.py argv and stream its stdout/stderr.",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only score; expect CSVs already under --out-dir.",
    )
    p.add_argument("--summary-csv", default=None, metavar="PATH")

    args, ridge_extra = p.parse_known_args()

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
        f">> Walk-forward linear (baseline_ridge): {args.n_windows} windows × "
        f"{wd_blurb} trading days between starts (step={args.window_step}); "
        f"cv-folds={args.cv_folds} per window",
        flush=True,
    )
    print(
        f"   first window {runs[0][1]} → {runs[0][2]}  |  last {runs[-1][1]} → {runs[-1][2]}",
        flush=True,
    )
    print(
        f">> Train boundary (baseline_ridge + {args.features_module}): supervised rows date ≤ "
        f"as-of minus {forward_h} stock sessions; see train_latest_row_date in the summary CSV.",
        flush=True,
    )

    stock_days = prices["date"].to_numpy()
    rows: list[dict] = []

    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_ridge_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd: list[str] = [
                sys.executable,
                str(ROOT / "baseline_ridge.py"),
                "--features-module",
                args.features_module,
                "--prices",
                args.prices,
                "--index",
                args.index,
            ]
            cmd.extend(_normalize_forwarded_argv(ridge_extra))
            if args.top_k is not None:
                cmd.extend(["--top-k", str(args.top_k)])
            if args.estimator is not None:
                cmd.extend(["--estimator", args.estimator])
            if args.scaler is not None:
                cmd.extend(["--scaler", args.scaler])
            if args.alphas is not None:
                cmd.extend(["--alphas", args.alphas])
            if args.l1_ratios is not None:
                cmd.extend(["--l1-ratios", args.l1_ratios])
            if args.huber_epsilon is not None:
                cmd.extend(["--huber-epsilon", args.huber_epsilon])
            if args.recency_half_life is not None:
                cmd.extend(["--recency-half-life", str(args.recency_half_life)])
            if args.val_days is not None:
                cmd.extend(["--val-days", str(args.val_days)])
            if args.embargo_days is not None:
                cmd.extend(["--embargo-days", str(args.embargo_days)])
            cmd.extend(["--cv-folds", str(args.cv_folds)])
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )

            if args.verbose_linear:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> Ridge/linear {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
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
