# Feature expansion ideas (beyond `features.py`)

**Context:** The baseline builds a per-stock panel from `data/prices.parquet` (forward-adjusted OHLCV, optional `turnover`) and adds three cross-sectional percentile ranks. The supervision target is the **5-day forward total return** on adjusted close.

This note lists **additive** feature families that are common in equity cross-sectional ML and align with the competition constraints (no look-ahead, train from scratch, timestamped public data only).

---

## What the baseline already covers

| Theme | Implemented |
| --- | --- |
| Short/medium momentum | `ret_1d` … `ret_60d` |
| Realized volatility | `vol_20d`, `vol_20d_rank` |
| Liquidity / activity | `volume_z_20d`, `turnover_ma_20d` |
| Trend / mean reversion vs MAs | `close_over_ma20`, `close_over_ma60`, `rsi_14` |
| Cross-section | ranks for `ret_5d`, `ret_20d`, `vol_20d` |

Gaps relative to a stronger practice stack: **high/low/open**, **range and intraday structure**, **longer-horizon risk and skew**, **benchmark-relative signals** (`data/index.parquet`), and **richer cross-sectional normalization** (industry, size, or regression residuals if you add fundamentals or proxies).

---

## 1. OHLC and range (use existing columns)

These only need `open`, `high`, `low`, `close` and are cheap to compute.

- **Overnight vs intraday:** e.g. `(open / close.shift(1) - 1)` vs `(close / open - 1)` for the same day; captures gap and session return separately.
- **High–low range:** `(high - low) / close` (or over a rolling window: average range / ATR-style). Stabilizes across price levels better than raw points.
- **Close location in range:** `(close - low) / (high - low)` (handle zero range). Often informative for short-horizon continuation vs reversal.
- **Shadow / body ratios:** candlestick-style decomposition of open–close vs wicks (optional; many are correlated—ablation matters).

**Why it can help:** Momentum on `close` alone misses **intraday dispersion** and **overnight risk**, which often carry incremental cross-sectional information in A-shares.

---

## 2. Longer-window risk shape (still price-only)

- **Longer volatility:** e.g. 60d std of daily returns; **vol ratio** `vol_20d / vol_60d` as a “vol term structure” proxy.
- **Downside vs upside volatility:** semivariance or separate std of negative vs positive days (asymmetric risk).
- **Return skew / tail:** rolling skewness or kurtosis of daily returns (use longer windows, e.g. 60–120d, and expect noise—often paired with strong regularization or tree depth limits).
- **Drawdown / distance from peak:** `(close / rolling_max(close, n) - 1)` for n = 60 or 252.

**Why it can help:** The target is **5-day**; medium-horizon **risk and crash-recovery** state can rank names differently than raw past return.

---

## 3. Benchmark-relative and “residual” momentum

You have **`data/index.parquet`** (CSI500 index). For each date, you can align stock returns to index returns:

- **Beta or correlation** vs index over a rolling window (e.g. 60d): estimated with simple OLS or rolling cov/var.
- **Excess return momentum:** `ret_kd_stock - ret_kd_index` for k ∈ {5, 20, 60} (or the **rank / z-score** of that spread cross-sectionally).
- **Market-adjusted reversal:** short-term stock return minus what you’d expect from its recent beta and index move (heavier to implement but standard in factor literature).

**Why it can help:** The grading objective is **excess vs benchmark**; features that emphasize **idiosyncratic** strength/weakness often align better than raw total return.

---

## 4. Liquidity and trading friction proxies (OHLCV-only)

Beyond volume z-score and average turnover:

- **Turnover volatility or z-score:** rolling std or z of turnover (spikes often precede stress or rebalancing effects).
- **Amihud illiquidity proxy:** `mean(|ret_1d| / amount)` over 20d (use `amount` if present and positive; handle zeros carefully).
- **Volume trend:** slope or ratio of short MA to long MA of volume (capacity / attention).
- **Dollar volume rank** cross-sectionally (size of the name in the tradable basket).

**Why it can help:** In live portfolios with **position caps**, realistic rankings favor names where predicted edge is not dominated by **untradeable** illiquidity.

---

## 5. Cross-sectional structure (no extra data)

- **More ranks or z-scores:** any continuous feature you add can be converted to **pct_rank by date** (as you already do for returns and vol). Trees benefit from monotonic transforms; **ranks reduce outlier impact**.
- **Industry neutralization:** if you add a sector/industry column from a **public** mapping (timestamped ≤ deadline), regress or subtract **industry-mean** each day from signals to reduce sector bets unless you want deliberate sector tilts.
- **Size / price style:** log market cap or log(float) if you merge fundamentals; cross-sectional rank of **price level** is a crude substitute and is risky as a “quality” signal—treat as experimental.

---

## 6. Calendar and listing microstructure (A-share specifics)

- **ST / risk alert flags, suspension density** (if you derive from public security master data): recent halts correlate with bad realizability.
- **Days since list / rebalance proximity:** index rebalance windows can shift microstructure; simple day-of-week or “weeks since event” dummies are weak but sometimes used as controls.
- Respect **holiday gaps** in the panel when computing rolling windows (your pipeline already uses trading dates; keep alignment consistent).

---

## 7. Fundamentals and estimates (if you allow the engineering cost)

The baseline docstring already points here. Typical cross-sectional additions:

- **Value:** EP, BP, SP; **profitability:** ROE, margin stability; **leverage:** debt-to-assets; **growth:** YoY revenue/earnings with sane staleness rules.
- **Analyst / estimate revisions** (public, delayed) if licensed and timestamp-clean.

**Critical:** align **announcement dates** and **report periods** to avoid **point-in-time leakage**; use only data knowable on feature date `t`.

---

## 8. Modeling hygiene (not “features,” but affects what works)

- **Leakage:** any forward shift for the target must match the horizon; no same-bar high/low if your label is close-to-close unless you define an explicit tradable rule.
- **Validation:** time-series CV by **date blocks**; report rank IC and stability across folds (MEMORY.md warns IC is noisy).
- **Capacity:** ensemble or rank models that overfit microcaps rarely survive caps and live frictions—liquidity features and turnover penalties in the objective or post-processing can matter.

---

## Suggested priority order (if iterating quickly)

1. **Benchmark-relative** momentum/vol spreads using `index.parquet`.
2. **Range / overnight vs intraday** decomposition from OHLC.
3. **Longer-horizon vol ratio and drawdown-from-peak** (simple, robust).
4. **Richer liquidity** (Amihud-style, turnover spike) if `amount`/`turnover` are clean in your snapshot.
5. **Fundamentals / industry** once the price-only lift plateaus—biggest gain potential, highest data-risk.

---

*Prepared from review of `features.py` and `MEMORY.md`; no code or experiments were run for this note.*
