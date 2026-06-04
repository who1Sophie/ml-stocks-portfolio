# ML methods for stock market (tabular / factor-style setups)

Short comparison of common approaches when features are mostly **tabular** (returns, volatility, factors, engineered lags, etc.). This is not investment advice.

## Summary table

| Method | Strengths | Weaknesses | When to prioritize |
|--------|-----------|------------|---------------------|
| **Linear / Lasso / Ridge** | Fast, stable, easy to explain; good baseline | Misses strong nonlinearities unless you build nonlinear features | First sanity check; small data; interpretability first |
| **GBDT (XGBoost, LightGBM, CatBoost)** | Strong on noisy tabular data; few assumptions; fast iteration; feature importance | Overfits to noise if depth/regularization are loose; not native sequence | **Default “first real model”** for factor / panel features |
| **DNN (MLP on tabular)** | Flexible; can combine with other heads later | Often needs more data and tuning; harder to debug; may lose to GBDT on plain tables | Large data + a reason beyond trees (e.g. joint representation learning) |
| **RNN / LSTM** | Built for ordered sequences over time | High overfitting risk; sample efficiency vs parameters; more validation risk | Hypothesis is path-dependent in **raw** time series |
| **Transformer** | Strong for long-range structure and (often) text | Heavy data/compute; easy to overfit; setup complexity | Lots of text/sequence data and careful validation |
| **Hybrid** (e.g. GBDT + text encoder) | Plays to each modality’s strength | More moving parts; integration and leakage checks | After strong unimodal baselines exist |

## Suggested try order (typical tabular market ML)

1. **Regularized linear** model on your features (quick, credible baseline).
2. **LightGBM or XGBoost** (or CatBoost with heavy categoricals) with **time-aware / walk-forward** validation and **leakage checks**—usual first serious model for tabular factors.
3. If sequences or text clearly matter and baselines leave room: **RNN/Transformer** on that slice, or a **hybrid** (e.g. GBDT on tabular + model on sequences), rather than a large end-to-end DNN on everything at once.

**Bottom line:** For classic **factor / cross-sectional** problems, a tuned **GBDT** after a linear baseline is usually the fastest path to a strong, debuggable model; treat **DNNs** as a second step when you have scale and a clear inductive bias (sequences, text, multimodal inputs).
