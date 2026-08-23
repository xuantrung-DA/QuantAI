# QuantAI V2 — Verified CV Metrics

V2 is currently at Phase 1. No predictive or financial metric has been produced.

Verified V2 engineering evidence as of 2026-08-23:

- **29/29 V2 contract tests passed** for causal availability, immutable/redacted manifests,
  provider schemas, bounded public adapters, exact download authorization, execution timing,
  relative targets and date-local transforms.
- **87/87 Python repository tests passed**; the clean-checkout CI-safe selection contains
  **82 passing tests with 5 real-data tests deselected**.
- Source audit invoked **zero network requests and zero training jobs**; both V1 and V2 final
  holdouts remained unaccessed.

Verified engineering claims will be generated only from machine-readable reports and tests.
Planned tracked fields include:

```text
assets, dates, panel rows, features, point-in-time records,
temporal folds, unseen-asset folds, OOF predictions,
Rank IC, ICIR, net excess return, excess Sharpe,
positive-fold ratio, worst-fold Sharpe, turnover, cost,
hard constraint violations, serving parity/latency and test count
```

Until the dataset is built, no V2 alpha, portfolio or model-quality claim is permitted.
