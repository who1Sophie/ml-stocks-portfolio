"""
**features_new** — ``feature_1_nicholai_extended`` plus grouped long-horizon / risk-shape adds.

New columns (four total, in two toggle groups)
----------------------------------------------
**long_relative** (vs CSI index close, same calendar as stock):

- ``ret_10d_ex_idx`` — stock ``ret_10d`` minus index 10-session return
- ``ret_20d_ex_idx`` — stock ``ret_20d`` minus index 20-session return

**risk_shape**

- ``dd_20d`` — drawdown vs trailing 20-session high: ``close / rolling_max_20(close) - 1``
- ``vol_ratio_20_60`` — short vs long vol: ``std(ret_1d,20) / (std(ret_1d,60) + eps)``

Ablations
---------
Active feature set = union of selected **groups**. Control with env before import / subprocess::

    FEATURES_NEW_GROUPS=extended,long_relative,risk_shape

``extended`` = all columns from ``feature_1_nicholai_extended.FEATURE_COLUMNS`` (default Nicholai-ext
stack). Omit a group to drop only those adds (base extended still runs full ``build_features``).

Examples::

    FEATURES_NEW_GROUPS=extended,long_relative python baseline_xgboost.py --features-module features_new ...

    python features_new.py --list-groups
    python features_new.py --show-columns --groups extended risk_shape
    python features_new.py --ablation-matrix
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_1_nicholai_extended as _ext

# Re-export label contract (unchanged)
TARGET_COLUMN = _ext.TARGET_COLUMN
FORWARD_HORIZON = _ext.FORWARD_HORIZON

_VOL_FLOOR = _ext._VOL_FLOOR

# ---------------------------------------------------------------------------
# Groups: names -> feature column names (additive on top of Nicholai extended)
# ---------------------------------------------------------------------------

LONG_RELATIVE_FEATURES: list[str] = ["ret_10d_ex_idx", "ret_20d_ex_idx"]
RISK_SHAPE_FEATURES: list[str] = ["dd_20d", "vol_ratio_20_60"]

NEW_FEATURE_COLUMNS: list[str] = LONG_RELATIVE_FEATURES + RISK_SHAPE_FEATURES

FEATURE_GROUP_DEFS: dict[str, list[str]] = {
    "extended": list(_ext.FEATURE_COLUMNS),
    "long_relative": list(LONG_RELATIVE_FEATURES),
    "risk_shape": list(RISK_SHAPE_FEATURES),
}

DEFAULT_FEATURE_GROUPS: tuple[str, ...] = ("extended", "long_relative", "risk_shape")


def _groups_from_env() -> tuple[str, ...]:
    raw = os.environ.get("FEATURES_NEW_GROUPS", "")
    if raw.strip():
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
        return tuple(parts)
    return DEFAULT_FEATURE_GROUPS


def resolve_feature_columns(groups: tuple[str, ...] | list[str] | None = None) -> list[str]:
    """Return ordered feature column list for the given group names (union, first-seen wins)."""
    gnames = list(groups) if groups is not None else list(_groups_from_env())
    unknown = [g for g in gnames if g not in FEATURE_GROUP_DEFS]
    if unknown:
        raise ValueError(
            f"Unknown FEATURES_NEW_GROUPS entries: {unknown}. "
            f"Known: {sorted(FEATURE_GROUP_DEFS)}"
        )

    seen: set[str] = set()
    cols: list[str] = []
    for g in gnames:
        for c in FEATURE_GROUP_DEFS[g]:
            if c not in seen:
                seen.add(c)
                cols.append(c)
    return cols


FEATURE_COLUMNS: list[str] = resolve_feature_columns()


def _attach_long_index_excess(panel: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    ix = index_df.sort_values("date").copy()
    ix["date"] = pd.to_datetime(ix["date"])
    ic = ix["close"].astype(float)
    ix["idx_ret_10d"] = ic.pct_change(10)
    ix["idx_ret_20d"] = ic.pct_change(20)
    m = ix[["date", "idx_ret_10d", "idx_ret_20d"]]
    out = panel.merge(m, on="date", how="left")
    out["ret_10d_ex_idx"] = out["ret_10d"] - out["idx_ret_10d"]
    out["ret_20d_ex_idx"] = out["ret_20d"] - out["idx_ret_20d"]
    return out.drop(columns=["idx_ret_10d", "idx_ret_20d"], errors="ignore")


def _add_risk_shape_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"].astype(float)
    roll_max = close.rolling(20, min_periods=5).max()
    df["dd_20d"] = close / (roll_max + _VOL_FLOOR) - 1.0
    r1 = df["ret_1d"].astype(float)
    v20 = r1.rolling(20, min_periods=5).std()
    v60 = r1.rolling(60, min_periods=10).std()
    df["vol_ratio_20_60"] = v20 / (v60.abs() + _VOL_FLOOR)
    return df


def _add_risk_shape_per_stock(panel: pd.DataFrame) -> pd.DataFrame:
    gb = panel.groupby("stock_code", group_keys=True)
    try:
        aug = gb.apply(_add_risk_shape_cols, include_groups=False)
    except TypeError:
        aug = gb.apply(_add_risk_shape_cols)
        if "stock_code" in aug.columns:
            aug = aug.reset_index(drop=True)
        else:
            aug = aug.reset_index(level=0).reset_index(drop=True)
    else:
        aug = aug.reset_index(level=0).reset_index(drop=True)

    return aug


def build_features(
    prices: pd.DataFrame,
    index_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    panel = _ext.build_features(prices, index_df=index_df)

    idx = index_df if index_df is not None else _ext._load_default_index()

    panel = _attach_long_index_excess(panel, idx)
    panel = _add_risk_shape_per_stock(panel)
    return panel


def training_frame(panel: pd.DataFrame, min_date=None, max_date=None) -> pd.DataFrame:
    df = panel.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    if min_date is not None:
        df = df[df["date"] >= pd.Timestamp(min_date)]
    if max_date is not None:
        df = df[df["date"] <= pd.Timestamp(max_date)]
    return df


def prediction_frame(panel: pd.DataFrame, as_of=None) -> pd.DataFrame:
    if as_of is None:
        as_of = panel["date"].max()
    as_of = pd.Timestamp(as_of)
    df = panel[panel["date"] == as_of].dropna(subset=FEATURE_COLUMNS).copy()
    return df


# ---------------------------------------------------------------------------
# CLI — list groups, show resolved columns, emit ablation combos
# ---------------------------------------------------------------------------


def _cli(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    p = argparse.ArgumentParser(
        description="features_new: inspect feature groups and env-based ablations.",
    )
    p.add_argument("--list-groups", action="store_true", help="Print defined group names and sizes.")
    p.add_argument(
        "--show-columns",
        action="store_true",
        help="Print resolved FEATURE_COLUMNS for --groups (default: env or full default).",
    )
    p.add_argument(
        "--groups",
        nargs="*",
        default=None,
        metavar="GROUP",
        help="Subset of: extended long_relative risk_shape. Default: FEATURES_NEW_GROUPS or all three.",
    )
    p.add_argument(
        "--ablation-matrix",
        action="store_true",
        help="Print nonempty group combinations (for shell loops / experiment matrix).",
    )
    args = p.parse_args(argv)

    if args.list_groups:
        print("Known groups (FEATURE_GROUP_DEFS):\n")
        for name, cols in sorted(FEATURE_GROUP_DEFS.items()):
            print(f"  {name}: {len(cols)} columns")
        print(f"\nAdditive new columns (not in Nicholai extended): {NEW_FEATURE_COLUMNS}")

    if args.show_columns:
        g = tuple(args.groups) if args.groups else _groups_from_env()
        cols = resolve_feature_columns(g)
        print(f"groups: {' '.join(g)}")
        print(f"n_features: {len(cols)}")
        for c in cols:
            print(f"  {c}")

    if args.ablation_matrix:
        base_groups = ("extended", "long_relative", "risk_shape")
        print("# Copy-paste shells (each line is one ablation run).")
        print("# export FEATURES_NEW_GROUPS=... before importing or run in a fresh subprocess.\n")
        for r in range(1, len(base_groups) + 1):
            for combo in itertools.combinations(base_groups, r):
                if "extended" not in combo:
                    continue
                tag = "+".join(combo)
                csv = ",".join(combo)
                print(f'# {tag} ({len(resolve_feature_columns(combo))} feats)')
                print(f'export FEATURES_NEW_GROUPS="{csv}"')
                print()

    if not (args.list_groups or args.show_columns or args.ablation_matrix):
        p.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
