# Learned router training result

Verified 2026-08-23. The learned hard router was evaluated after the oracle
headroom gate opened research for h5/h20. No final holdout was accessed and no
router was promoted.

## Protocol

- 29 cheap causal regime/liquidity/dependence features; no ticker identity.
- Training uses only strictly prior OOF time folds.
- The evaluation asset fold is removed from router training, preserving unseen-
  asset behavior.
- Two lightweight candidates: regularized logistic regression and a 60-tree,
  depth-3 LightGBM router.
- Loss-gap sample weights, hard top-1 selection, hysteresis and a conservative
  best-static fallback when router confidence is low.
- Native JSON artifacts, checksums and per-row routing decisions are retained.

Each candidate produced 58,968 routed OOF rows across 9 evaluation time folds,
5 asset folds and h5/h20; each report contains 90 time/asset cells.

## Result

The nonlinear router was the stronger candidate, but still failed:

| Horizon | Relative loss vs best-static | Improved time folds | Oracle-choice accuracy | Switch rate |
|---|---:|---:|---:|---:|
| h5 | -0.010% | 22.22% | 51.80% | 0.80% |
| h20 | -0.058% | 44.44% | 55.38% | 2.56% |

The cost-aware routed portfolio also failed. Its best positive excess result was
only 0.137% annualized excess return and 0.066 excess Sharpe; 55.56% of folds
were positive and worst excess-fold Sharpe was -1.628.

The original oracle headroom is real but is not predictable from the available
causal context with either tested lightweight family. The router therefore adds
complexity without improving best-static expert performance.

## Decision

- `router_predictive_gate_pass=false`
- `alpha_gate_pass=false`
- `rl_training_allowed=false`
- learned router, deep experts and RL remain unpromoted

Evidence:

- `artifacts/router/01fc9a3eb5e91a27/router_report.json`
- `artifacts/router/01fc9a3eb5e91a27_nonlinear/router_report.json`
- `reports/backtest/01fc9a3eb5e91a27/router_nonlinear_cost_aware.json`
