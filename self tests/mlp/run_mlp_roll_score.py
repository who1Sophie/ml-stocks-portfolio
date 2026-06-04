#!/usr/bin/env python3
"""Train ``baseline_mlp.py`` on rolling as-of dates and score each portfolio with ``score_submission.py``.

Defaults: **20** windows, **5** index trading sessions per score window (**4** on the **last**
window—short week before Labour Day 2026—see ``--last-window-trading-days``), **7** sessions
between window starts, anchored with ``--roll-end 20260430`` (last window **2026-04-27 → 2026-04-30**).
Aggregate output includes **mean / std / min / max**
of excess (percentage points) and **% of windows with positive excess**.

Walk-forward (Phase B): build **evaluation windows** from the CSI500 index calendar, train/score
each window with **no look-ahead** (same ``as-of`` / embargo rules as ``baseline_mlp.py``).

**Window selection is deterministic** — consecutive blocks from the CSI500 **index** calendar in
calendar order. Nothing is sampled or shuffled.

**No look-ahead into the score window:** each ``baseline_mlp.py`` call uses
``training_frame(..., max_date=train_cutoff)`` where ``train_cutoff`` is **``FORWARD_HORIZON``
trading sessions before** ``--as-of`` (same as a one-off train). So every supervised training row
is dated **on or before** that cutoff; targets never require prices beyond what that horizon
allows relative to window start. **Prediction** uses features on ``--as-of``, which we set to
the **first session of the score window** (same convention as the original fixed roll script).
See ``baseline_mlp.py`` (cutoff near ``--as-of``) and your feature module’s ``training_frame``.

Requires ``data/prices.parquet`` and ``data/index.parquet`` covering all score windows.
``--as-of`` is set to each window’s **start** date (same convention as fixed-date runs).

**Rolling score default:** each window runs ``baseline_mlp.py`` with ``--no-hparam-sweep``
(``--mlp-sweep`` turns that off if you want per-window hyperparameter CV). Pass explicit
single-value grids (e.g. ``--alphas 3e-4``) via forwarded args so every window uses the
same hyperparameters; each run still **retrains** only on data **before** that window's ``as-of``.

First-class knobs (see ``--help``) are forwarded to every ``baseline_mlp.py`` subprocess. Any
**other** tokens are still forwarded as well.

``--prices`` and ``--index`` given to *this* script are always passed to each MLP run.

Example (fixed hparams; sweep is off by default on this script):

``python run_mlp_roll_score.py --features-module features_1 --alphas 3e-4 --learning-rate-init 3e-3 --max-iter 200 --hidden 128,64 --max-train-days 504``

First-class ``--alphas``, ``--learning-rate-init``, and ``--max-iter`` are forwarded after any extra args so they win over duplicates.

Anchor the roll at the latest index date instead of the default 20260424:

``python run_mlp_roll_score.py --roll-end-latest``

Example (custom window count / length):

``python run_mlp_roll_score.py --n-windows 10 --window-trading-days 5 --window-step 5 --roll-end-latest``
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from score_submission import DATA_DIR, score_window

ROOT = Path(__file__).resolve().parent


def latest_train_row_date_for_asof(
    as_of_ymd: str,
    stock_trading_dates: np.ndarray,
    forward_horizon: int,
) -> str:
    """Latest row date allowed in ``training_frame(..., max_date=...)`` for ``baseline_mlp``.

    Mirrors ``baseline_mlp``: ``train_cutoff = trading_dates[as_of_idx - FORWARD_HORIZON]``.
    """
    d = np.sort(pd.to_datetime(stock_trading_dates).unique())
    ts = pd.Timestamp(as_of_ymd).normalize()
    i = int(np.searchsorted(d, np.datetime64(ts)))
    if i >= len(d) or pd.Timestamp(d[i]).normalize() != ts:
        raise ValueError(
            f"as-of {as_of_ymd} is not a stock-panel trading day "
            f"(first: {pd.Timestamp(d[0]).date()}, last: {pd.Timestamp(d[-1]).date()})."
        )
    j = max(0, i - int(forward_horizon))
    return pd.Timestamp(d[j]).strftime("%Y-%m-%d")


def build_roll_runs(
    trading_dates: np.ndarray | pd.DatetimeIndex,
    *,
    n_windows: int,
    window_trading_days: int,
    window_step: int,
    roll_start: pd.Timestamp | None = None,
    roll_end: pd.Timestamp | None = None,
    last_window_trading_days: int | None = None,
) -> list[tuple[str, str, str]]:
    """Return ``(as_of_YYYYMMDD, score_start_YYYYMMDD, score_end_YYYYMMDD)`` rows.

    * **Deterministic:** consecutive index sessions in chronological order (not random).
    * Windows ``0 … n_windows-2`` span ``window_trading_days`` **consecutive index sessions**
      (inclusive each). If ``last_window_trading_days`` is set, the **last** window uses that length
      instead (e.g. a short week before a holiday).
    * ``as_of`` equals the window **start** session (forwarded to ``baseline_mlp --as-of``).
    * ``window_step``: sessions between window **starts** (must be >= 1). Pass explicitly
      from the CLI (default in ``run_mlp_roll_score.py`` is **7**).

    If ``roll_start`` is set, the first window starts that day. Otherwise windows are placed so
    the **last** window ends on ``roll_end`` (default: last date in *trading_dates*).
    """
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1")
    if window_trading_days < 1:
        raise ValueError("window_trading_days must be >= 1")

    last_td = (
        int(last_window_trading_days)
        if last_window_trading_days is not None
        else int(window_trading_days)
    )
    if last_td < 1:
        raise ValueError("last_window_trading_days must be >= 1 when provided")

    d = pd.to_datetime(trading_dates)
    d = np.sort(np.unique(d))
    if len(d) == 0:
        raise ValueError("trading_dates is empty")

    step = int(window_step)
    if step < 1:
        raise ValueError("window_step must be >= 1")

    need = (n_windows - 1) * step + last_td
    if len(d) < need:
        raise ValueError(
            f"Need at least {need} index trading days for {n_windows} windows "
            f"(step={step}, last window {last_td} sessions); "
            f"calendar has {len(d)}."
        )

    if roll_start is not None:
        rs = pd.Timestamp(roll_start).normalize()
        base = int(np.searchsorted(d, np.datetime64(rs)))
        if base >= len(d) or pd.Timestamp(d[base]).normalize() != rs:
            raise ValueError(
                f"--roll-start {roll_start.date()} is not an index trading day "
                f"(first: {pd.Timestamp(d[0]).date()}, last: {pd.Timestamp(d[-1]).date()})."
            )
        last_end_i = base + (n_windows - 1) * step + last_td - 1
        if last_end_i >= len(d):
            raise ValueError(
                f"From --roll-start, need index dates through position {last_end_i} "
                f"(only {len(d)} dates)."
            )
    elif roll_end is not None:
        re = pd.Timestamp(roll_end).normalize()
        iend = int(np.searchsorted(d, np.datetime64(re), side="right") - 1)
        if iend < 0 or pd.Timestamp(d[iend]).normalize() != re:
            raise ValueError(
                f"--roll-end {roll_end.date()} is not an index trading day "
                f"(first: {pd.Timestamp(d[0]).date()}, last: {pd.Timestamp(d[-1]).date()})."
            )
        base = iend - need + 1
        if base < 0:
            raise ValueError(
                f"Not enough history before --roll-end for {n_windows} windows "
                f"(need {need} sessions ending on {re.date()})."
            )
    else:
        iend = len(d) - 1
        base = iend - need + 1
        if base < 0:
            raise ValueError(
                f"Index has only {len(d)} trading days; need {need} for "
                f"{n_windows} windows (step {step}, last window {last_td} sessions)."
            )

    runs: list[tuple[str, str, str]] = []
    for k in range(n_windows):
        s_i = base + k * step
        td_k = window_trading_days if k < n_windows - 1 else last_td
        e_i = s_i + td_k - 1
        ws = pd.Timestamp(d[s_i]).normalize()
        we = pd.Timestamp(d[e_i]).normalize()
        ymd = "%Y%m%d"
        runs.append((ws.strftime(ymd), ws.strftime(ymd), we.strftime(ymd)))

    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "submissions" / "mlp_roll"),
        help="Where to write submission CSVs (created if missing).",
    )
    p.add_argument(
        "--prices",
        default=str(DATA_DIR / "prices.parquet"),
        help="Path passed to scoring (and implicitly used by baseline_mlp default).",
    )
    p.add_argument(
        "--index",
        default=str(DATA_DIR / "index.parquet"),
        help="Index parquet for benchmark return in scoring.",
    )
    p.add_argument(
        "--features-module",
        default="features_1",
        help="Forwarded to baseline_mlp.py (module name, e.g. features_1, features_orig).",
    )
    p.add_argument(
        "--alphas",
        default=None,
        metavar="A",
        help=(
            "Forwarded to baseline_mlp.py: comma-separated L2 penalty grid. "
            "With default --no-hparam-sweep, only the first value is used — pass a single "
            "number for fixed rolling. Omit to use baseline_mlp.py default grid."
        ),
    )
    p.add_argument(
        "--learning-rate-init",
        default=None,
        metavar="LR",
        help=(
            "Forwarded to baseline_mlp.py: Adam learning_rate_init. "
            "Pass one value for fixed rolling; omit to use baseline_mlp.py default (1e-3)."
        ),
    )
    p.add_argument(
        "--max-iter",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Forwarded to baseline_mlp.py: MLPRegressor max_iter. "
            "Omit to use baseline_mlp.py default (200)."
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
        help=(
            "Length of each score window in **index** trading sessions (default: 5; Mon–Fri style). "
            "Windows 0..N-2 use this; the last window uses ``--last-window-trading-days`` unless set equal."
        ),
    )
    p.add_argument(
        "--last-window-trading-days",
        type=int,
        default=4,
        metavar="D_LAST",
        help=(
            "Length of the **last** score window only (default: 4 for 2026-04-27–04-30 vs Labour Day). "
            "Set equal to ``--window-trading-days`` for uniform-length windows."
        ),
    )
    p.add_argument(
        "--window-step",
        type=int,
        default=7,
        metavar="S",
        help=(
            "Index trading sessions between window **starts** (default: 7). "
            "Use 1 for sliding windows."
        ),
    )
    p.add_argument(
        "--roll-start",
        default=None,
        metavar="YYYYMMDD",
        help=(
            "First window **start** date (index session). Mutually exclusive with anchoring "
            "via --roll-end / --roll-end-latest."
        ),
    )
    p.add_argument(
        "--roll-end",
        default="20260430",
        metavar="YYYYMMDD",
        help=(
            "Last window **end** date (index session). Default: 20260430 "
            "(last score window 20260427→20260430 with default 5+4-day geometry). "
            "Ignored if --roll-start set."
        ),
    )
    p.add_argument(
        "--roll-end-latest",
        action="store_true",
        help=(
            "Last window ends on the **last** index date in --index (overrides default --roll-end). "
            "Ignored if --roll-start set."
        ),
    )
    p.add_argument(
        "--mlp-sweep",
        action="store_true",
        help=(
            "Run baseline_mlp **with** hyperparameter CV on each window (omit --no-hparam-sweep). "
            "Default: inject --no-hparam-sweep so each window is one train+predict using only "
            "history before that window, with fixed hparams from your grid’s first values "
            "(pass e.g. a single --alphas to lock alpha)."
        ),
    )
    p.add_argument(
        "--verbose-mlp",
        action="store_true",
        help=(
            "Print each baseline_mlp.py invocation (full argv) and stream its stdout/stderr. "
            "Default: quiet subprocess; only a one-line progress line per window; on failure, "
            "replay captured stdout/stderr before exiting."
        ),
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Only score; expect CSVs already present under --out-dir.",
    )
    p.add_argument(
        "--summary-csv",
        default=None,
        metavar="PATH",
        help=f"Write per-window metrics CSV (default: <out-dir>/roll_summary.csv).",
    )
    args, mlp_extra = p.parse_known_args()

    if args.roll_start and args.roll_end_latest:
        p.error("use at most one of --roll-start / --roll-end-latest")

    try:
        _feat = importlib.import_module(args.features_module)
        forward_h = int(_feat.FORWARD_HORIZON)
    except ImportError as e:
        raise SystemExit(
            f"Cannot import --features-module {args.features_module!r}: {e}\n"
            "Run from the repo root or set PYTHONPATH."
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
        f">> Walk-forward: {args.n_windows} windows × {wd_blurb} index sessions between starts "
        f"(step={args.window_step})",
        flush=True,
    )
    print(
        f"   first window {runs[0][1]} → {runs[0][2]}  |  last {runs[-1][1]} → {runs[-1][2]}",
        flush=True,
    )
    print(
        ">> Window selection: deterministic index sessions; anchor: "
        "--roll-start, or --roll-end-latest (last index date), or default --roll-end 20260430.",
        flush=True,
    )
    print(
        f">> Train boundary (baseline_mlp + {args.features_module}): supervised rows have "
        f"date ≤ as-of minus {forward_h} stock-market sessions; see column "
        f"train_latest_row_date in the summary CSV.",
        flush=True,
    )

    if not args.mlp_sweep:
        print(
            ">> Rolling score: injecting --no-hparam-sweep per window (use --mlp-sweep to tune each window).",
            flush=True,
        )

    stock_days = prices["date"].to_numpy()

    rows: list[dict] = []

    for i, (as_of, w_start, w_end) in enumerate(runs):
        sub_path = out_dir / f"submission_mlp_asof_{as_of}_win{i:02d}.csv"

        if not args.skip_train:
            cmd = [
                sys.executable,
                str(ROOT / "baseline_mlp.py"),
                "--features-module",
                args.features_module,
                "--prices",
                args.prices,
                "--index",
                args.index,
            ]
            if not args.mlp_sweep and "--no-hparam-sweep" not in mlp_extra:
                cmd.append("--no-hparam-sweep")
            cmd.extend(mlp_extra)
            if args.alphas is not None:
                cmd.extend(["--alphas", args.alphas])
            if args.learning_rate_init is not None:
                cmd.extend(["--learning-rate-init", args.learning_rate_init])
            if args.max_iter is not None:
                cmd.extend(["--max-iter", str(args.max_iter)])
            cmd.extend(
                [
                    "--as-of",
                    as_of,
                    "--out",
                    str(sub_path),
                ]
            )
            if args.verbose_mlp:
                print("\n" + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(ROOT), check=True)
            else:
                print(
                    f">> MLP {i + 1}/{len(runs)}  as-of {as_of}  →  {sub_path.name}",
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
