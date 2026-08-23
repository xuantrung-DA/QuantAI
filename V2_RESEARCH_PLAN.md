# QuantAI V2 Research Plan

## Execution order and review gates

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 | Frozen V1 boundary and V2 namespace | V1 verification unchanged |
| 1 | Source/license/sample audit | PIT fields and history verified |
| 2 | Frozen data, target, split and financial gate hashes | Explicit approval |
| 3 | Immutable ingestion | Checksums, resume and schema validation pass |
| 4 | Targets and cross-sectional feature store | Formula/timing tests pass |
| 5 | Data and adversarial leakage audit | Zero severe violations; final sealed |
| 6 | Signal diagnostics | Coverage, IC, quantiles and stability reported |
| 7–8 | Baseline OOF and IC analysis | Complete lineage across time/assets |
| 9–10 | Cost/risk portfolios and alpha gate | Scientific GO or NO-GO |
| 11–12 | Conditional experts/router/deep/RL | Only after explicit gates |
| 13–14 | Native serving and frozen candidate | Parity/security/runtime pass |
| 15 | One-time sealed evaluation | Separate exact authorization |

Current implementation checkpoint: provider adapters, immutable manifest generation,
schema/severe-quality validation, execution-aligned target formulas and date-local
cross-sectional transforms are implemented and unit-tested. Phase 1 cannot exit until the
credentialed sample audit verifies the real provider fields and license constraints.

## Research questions

1. Do PIT fundamentals and filing-event signals add stable Rank IC over momentum/value/quality?
2. Do sector-relative ranks generalize better than raw or market-adjusted return?
3. Which feature family survives time, asset, sector and cost stress?
4. Does beta/sector neutralization reveal alpha hidden by market exposure?
5. Is any complexity beyond Ridge and boosted trees economically justified?

## Compact baseline matrix

- Horizons: h20 and h60; h5 diagnostic only.
- Targets: primary sector-relative rank and secondary beta-residual return.
- Models: zero, historical mean, factor ranks, Ridge, Logistic, LightGBM, XGBoost.
- Profiles: one conservative and one regularized configuration.
- Seed 42 initially; 42/123/2026 only for finalists.
- No broad hyperparameter optimization, router, deep model or RL.

## Stop rules

Stop the current information contract if no signal family demonstrates stable causal IC, if
unseen-asset performance fails, or if all portfolios fail after costs. Do not retune the gate,
open final data or increase model complexity to manufacture a pass.
