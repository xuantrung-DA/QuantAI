# Product readiness audit — 2026-08-23

Final status: **RESEARCH_READY**. No live deployment was performed.

| Gate | Status | Evidence / blocker |
|---|---|---|
| Physical final-holdout isolation | PASS | 6,682 rows sealed; runtime has no sealed path |
| Feature/target timing and purge | PASS | 6,240 boundary-crossing target cells redacted |
| Full tree OOF lineage | PASS | 660/660 jobs, 330 partitions, 216,216 rows |
| XGBoost h5 investigation | PASS | median 83 trees; constant artifacts fail closed |
| Nested calibration protocol | PASS | early-stop/calibration/test separated |
| Time/asset/regime stability | PASS | 55 fold-cells per model/horizon + CI report |
| Naive/static/ensemble/oracle benchmark | PASS | oracle headroom exists for h5/h20 research |
| Learned router walk-forward | FAIL | logistic and shallow LightGBM both underperform best-static loss; nonlinear h5/h20: -0.010%/-0.058% |
| Cost/slippage/turnover backtest | PASS | Legacy h1 plus 4 fixed h5/h20 configs; 5,008 strategy-period rows; 0 hard violations |
| Cost-aware portfolio aggregate return | PASS | Best research candidate net Sharpe 1.128; modeled daily cost reduced >97% |
| Cross-fold excess-alpha stability | FAIL | Best-net candidate excess Sharpe 0.086, worst excess fold -1.142 |
| RL promotion | BLOCKED | strict excess-alpha gate failed; `rl_training_allowed=false` |
| Safe API + native runtime | PASS | active-registry E2E test; API key/host/rate/body controls; joblib rejected |
| Native parity + load audit | PASS | exact parity on 756 OOF rows; 0.228 ms p95 over 1,000 calls; 0 errors |
| Promoted native model | BLOCKED | safe candidate exported but alpha/router gates prohibit activation |
| Frontend/API integration | PASS | system-status API integrated; performance fixtures remain explicitly simulated |
| Exact serving lock + CI/container definitions | PASS | 17-package lock, non-root Dockerfile, Python/frontend/container CI jobs |
| Local container execution | BLOCKED | Docker Desktop/Linux engine unavailable on workstation |
| Final holdout | BLOCKED | intentionally sealed and never accessed |

## Severity register

- **P0:** none observed.
- **P1:** no cross-fold-stable excess-alpha portfolio; learned router adds no
  predictive value; native candidate cannot be promoted.
- **P2:** local container build unverified because Docker engine is unavailable;
  11/660 fold artifacts remain ineligible; frontend performance remains simulated
  by design until a model passes promotion.
- **P3:** one third-party deprecation warning; research universe is 26 ETFs and
  does not establish broad equity/IPO generalization.

`PRODUCT_READY_BEFORE_DEPLOY` is not awarded while any P1 remains.

Machine-readable terminal decision: `reports/product_readiness_terminal.json`.
