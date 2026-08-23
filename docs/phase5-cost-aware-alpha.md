# Phase 5: cost-aware alpha checkpoint

Verified on 2026-08-23. This checkpoint uses only the full tree OOF artifact and
`data/processed/research_panel.parquet`. It did not access `time_final`, train a
model, promote an artifact, or place an order.

## What changed

- Added `core/backtest/cost_aware.py`, a multi-period open-to-open simulator for
  h5/h20 signals.
- Added fixed experiment and acceptance contracts in `config/backtest.yaml`.
- Turnover is the change from drifted current weights, rather than an assumed
  full daily round trip.
- Costs include commission, half-spread, slippage, square-root ADV impact and a
  terminal liquidation charge.
- The simulator enforces gross, per-position, liquidity and turnover limits,
  supports no-trade bands, and audits all post-shield constraints.
- Both concentrated forecast portfolios and lower-turnover active tilts around
  equal weight are compared with equal-weight and inverse-volatility baselines.
- Promotion gates use excess returns versus equal weight, including worst-fold
  and percentage-positive-fold requirements. Absolute market-beta Sharpe cannot
  open the alpha or RL gates.

## Fixed experiment matrix

Four configurations were declared for h5/h20 with 5, 10 or 20-session
rebalancing. Each was evaluated with equal weight, inverse volatility, ensemble,
LightGBM and XGBoost signal portfolios, plus corresponding forecast-tilt
portfolios. The executable report contains 5,008 strategy-period rows across 11
OOF time folds.

## Results

- Mean daily forecast-strategy costs fell to approximately 0.04-0.20 bps in the
  tested configurations, versus 7.43 bps/day in the legacy daily-liquidation h1
  forecast simulation: more than 97% lower.
- After correcting turnover-cap re-projection and no-trade-band ramp-up, the
  highest absolute net Sharpe was 1.128 for h20/10-day LightGBM, with annualized
  excess return 0.555%, excess Sharpe 0.086, 63.64% positive excess folds and
  worst excess-fold Sharpe -1.142.
- The strongest aggregate excess Sharpe was 0.297 for the h20/20-day LightGBM
  tilt, but only 54.55% of excess folds were positive and its worst excess-fold
  Sharpe was -2.919. Aggregate performance is
  therefore not stable enough for promotion.
- Every tested portfolio recorded zero post-shield hard violations.
- `alpha_gate_pass=false` and `rl_training_allowed=false`.

These are research OOF results, not final-holdout, live, or investable performance
claims. The experiment matrix is descriptive on the same OOF research set and no
candidate is promoted from it.

## Evidence

- Report: `reports/backtest/01fc9a3eb5e91a27/cost_aware.json`
- Period-level audit: `reports/backtest/01fc9a3eb5e91a27/cost_aware_periods.parquet`
- Tests: `tests/test_evaluation.py`

## Gate decision

Learned-router research remains permitted by the separate oracle-headroom study,
but a production router and RL training remain blocked. The next alpha work must
improve cross-fold excess stability rather than optimize aggregate Sharpe on the
same OOF sample.
