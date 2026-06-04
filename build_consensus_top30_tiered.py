#!/usr/bin/env python3
"""Build 30-name tiered consensus from RF, Ridge, and XGB top-30 submissions."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PATHS = {
    "rf": ROOT / "submissions/rf_tuned.csv",
    "ridge": ROOT / "submission_ridge.csv",
    "xgb": ROOT / "submissions/xgb_ext_top30.csv",
}
OUT = ROOT / "submissions/consensus_top30_tiered.csv"
CONSTITUENTS = ROOT / "data/constituents.csv"

# Total portfolio mass by agreement tier (3-file > 2-file > 1-file)
ALPHA3, ALPHA2, ALPHA1 = 0.55, 0.30, 0.15
CAP = 0.10


def allocate_tier_proportional(codes: list[str], sum_w: list[float], budget: float) -> pd.Series:
    s = pd.Series(sum_w, index=codes, dtype=float)
    if s.sum() <= 1e-14:
        w = pd.Series(budget / len(s), index=codes, dtype=float)
    else:
        w = s / s.sum() * budget
    for _ in range(500):
        if (w <= CAP + 1e-12).all():
            break
        over = (w - CAP).clip(lower=0)
        excess = float(over.sum())
        w = w.clip(upper=CAP)
        el = w < CAP - 1e-12
        if excess <= 1e-12 or not el.any():
            break
        add = w[el].copy()
        if add.sum() <= 1e-14:
            add[:] = 1.0
        add = add / add.sum() * excess
        w.loc[el] = w.loc[el] + add
    w = w * (budget / w.sum())
    return w


def main() -> None:
    series: dict[str, pd.Series] = {}
    for key, p in PATHS.items():
        df = pd.read_csv(p, dtype={"stock_code": str})
        df["stock_code"] = df["stock_code"].str.zfill(6)
        series[key] = df.set_index("stock_code")["weight"].astype(float)

    cons = pd.read_csv(CONSTITUENTS, dtype={"stock_code": str})
    universe = set(cons["stock_code"].str.zfill(6))

    all_codes: set[str] = set()
    for s in series.values():
        all_codes |= set(s.index)
    all_codes &= universe

    rows = []
    for code in sorted(all_codes):
        votes = sum(1 for s in series.values() if code in s.index)
        sw = sum(float(s.loc[code]) for s in series.values() if code in s.index)
        rows.append({"stock_code": code, "votes": votes, "sum_w": sw})

    meta = pd.DataFrame(rows)
    meta = meta.sort_values(["votes", "sum_w"], ascending=[False, False]).reset_index(drop=True)
    top30 = meta.head(30).copy()

    n3 = int((top30["votes"] == 3).sum())
    n2 = int((top30["votes"] == 2).sum())
    n1 = int((top30["votes"] == 1).sum())

    a3, a2, a1 = ALPHA3, ALPHA2, ALPHA1
    if n3 == 0:
        a2 += a3
        a3 = 0.0
    if n2 == 0:
        a3 += a2 * 0.65
        a1 += a2 * 0.35
        a2 = 0.0
    if n1 == 0:
        a3 += a1 * 0.65
        a2 += a1 * 0.35
        a1 = 0.0
    sm = a3 + a2 + a1
    a3, a2, a1 = a3 / sm, a2 / sm, a1 / sm

    parts: list[pd.Series] = []
    sub3 = top30.loc[top30["votes"] == 3]
    if not sub3.empty and a3 > 0:
        parts.append(
            allocate_tier_proportional(
                sub3["stock_code"].tolist(),
                sub3["sum_w"].tolist(),
                a3,
            )
        )
    sub2 = top30.loc[top30["votes"] == 2]
    if not sub2.empty and a2 > 0:
        parts.append(
            allocate_tier_proportional(
                sub2["stock_code"].tolist(),
                sub2["sum_w"].tolist(),
                a2,
            )
        )
    sub1 = top30.loc[top30["votes"] == 1]
    if not sub1.empty and a1 > 0:
        # Equal within single-file tier so one model's sizing can't dominate.
        n = len(sub1)
        parts.append(pd.Series([a1 / n] * n, index=sub1["stock_code"].tolist(), dtype=float))

    w = pd.concat(parts)
    w = w / w.sum()

    out = w.reset_index()
    out.columns = ["stock_code", "weight"]
    out["stock_code"] = out["stock_code"].astype(str).str.zfill(6)
    out = out.sort_values("weight", ascending=False).reset_index(drop=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(out)} names, sum={out['weight'].sum():.6f})")


if __name__ == "__main__":
    main()
