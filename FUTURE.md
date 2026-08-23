# QuantAI Future Work and Production-Readiness Gates

This is the execution handoff for unfinished work. Read `PROJECT.md`, then
`PROJECT_V2.md`, `V2_DATA_CONTRACT.md` and this file before continuing V2.

The target state is **`PRODUCT_READY_BEFORE_DEPLOY`**. It means one frozen candidate is
reproducible, validated, cost/risk tested, safely servable and operationally observable.
It does **not** authorize broker connectivity, live orders or investment claims.

## 1. Current verified state

Snapshot: 2026-08-23, commit `0c76363`.

```text
V1                         = RESEARCH_READY
V1 alpha promotion         = FAIL
V1 learned router          = FAIL (does not beat best-static expert)
V1 RL                      = BLOCKED
V2                         = V2_PHASE_1_INGESTION_READY_SOURCE_BLOCKED
V2 training                = LOCKED
time_final_v2              = NOT CREATED / NOT ACCESSED
live deployment            = PROHIBITED
```

Verified engineering evidence:

- 87/87 Python tests pass locally.
- 82 clean-checkout tests pass; 5 real-data tests are intentionally deselected in CI.
- 29/29 V2 contract/foundation tests pass.
- Frontend, Python-contract and serving-container GitHub jobs pass.
- Sharadar, SEC EDGAR and Cboe adapters are bounded and origin-restricted.
- Download requires source permission, an explicit runtime flag and an exact approved
  provider/table/request/response-size scope.
- Raw snapshots and manifests are immutable, checksum-addressed and credential-redacted.
- Execution-aligned h20/h60 targets and date-local transforms are implemented on synthetic
  fixtures only.

No V2 predictive, portfolio or financial-performance claim exists yet.

## 2. Immediate external inputs required

These are blockers, not coding tasks:

1. Set `SHARADAR_API_KEY` locally. Never commit or paste it into a report.
2. Set `SEC_USER_AGENT` locally with application name and contact email.
3. Confirm that personal-research licensing is sufficient for the CV/research phase.
4. Obtain commercial/deployment rights before awarding production readiness.
5. Approve a narrow `source_sample` scope before changing
   `config/v2/data_download_authorization.yaml`.

The first authorization should be deliberately small: one table/provider at a time, one
request, bounded response size, bulk disabled unless the reviewed source requires it. Relock
the file immediately after the sample completes.

## 3. Required execution order

### Stage A — Credentialed source sample

- Download small Sharadar, SEC and Cboe samples through the guarded adapters.
- Persist raw checksum, capture time, redacted source URL, license scope and row count.
- Verify real provider schemas rather than adapting tests to malformed data.
- Reconcile Sharadar filing dates against SEC accepted timestamps on a representative sample.
- Document rate limits, retention and redistribution restrictions.

Exit gate: every contracted table passes schema/timing/license review with zero severe
violations. Otherwise stop at `BLOCKED_SOURCE_CONTRACT`.

### Stage B — Immutable full ingestion and canonical panel

- Ingest prices, fundamentals, membership, tickers, actions, events, SEC verification and VIX.
- Use `permaticker` as permanent identity; ticker remains display/audit metadata.
- Reconstruct historical S&P 500 membership and historical sector without current-state
  backfill.
- Reconcile splits, dividends, mergers, symbol changes and delistings.
- Generate point-in-time availability, age, missingness and data-quality fields.
- Build the research panel only through 2023-12-29.
- Physically isolate 2024-01-01 through 2025-12-31 as `time_final_v2`; redact all
  boundary-crossing labels. Do not open it.

Exit gate: immutable manifests and panel hashes reproduce exactly from the same inputs;
duplicate canonical keys, future joins, unknown availability and unhandled terminal events
are all zero.

### Stage C — Freeze contracts before training

- Freeze hashes for data, features, targets, folds, costs, constraints and financial gates.
- Record code revision, environment lock, seeds and authorization reference.
- Enable only the exact baseline job count in `config/v2/training_authorization.yaml`.
- Keep `allow_time_final_v1=false` and `allow_time_final_v2=false`.

Exit gate: a dry-run job plan proves that no path references either final holdout and every
job has deterministic lineage.

### Stage D — Signal diagnostics and baseline OOF

- Report coverage, missingness, staleness, cross-sectional dispersion and pairwise redundancy.
- Measure monthly Rank IC, IC decay, quantile spread and turnover by time, asset, sector and
  regime.
- Run required baselines: zero, historical mean, momentum/value/quality ranks, Ridge,
  Logistic, LightGBM and XGBoost.
- Use expanding walk-forward folds with horizon-matched purge, five-day embargo and five
  unseen-asset folds.
- Produce predictions only from models that were trained strictly before `as_of` and never
  trained on held-out assets.

Exit gate: complete OOF lineage with zero missing/duplicate prediction keys and zero leakage.
Model complexity is still locked at this point.

### Stage E — Cost/risk portfolios and scientific decision

- Evaluate top-decile long, rank-weighted long, decile long-short, beta-controlled and
  sector-neutral strategies.
- Apply turnover, transaction cost, spread/slippage, market impact and ADV capacity at
  0.5x, 1x and 2x cost.
- Compare against zero, equal-weight, factor baseline and best-static expert.
- Report confidence intervals, worst fold and positive-fold ratios by time, asset and regime.
- Write a machine-readable GO/NO-GO decision without changing the frozen thresholds.

Exit gate: all predictive and financial gates in section 4 pass. If they fail, retain
`RESEARCH_READY` and stop; do not open router, deep learning, RL or final data.

### Stage F — Conditional router, deep experts and RL

Router research is allowed only when at least two independent experts pass and the OOF oracle
demonstrates useful headroom. The online router must select one eligible expert before model
loading; dense five-expert inference is prohibited.

Deep experts are allowed only when tree/residual diagnostics show sequence-specific headroom
that cannot be captured by the compact baselines.

RL is allowed only after a deterministic cost-aware portfolio passes every alpha gate. RL
receives predictions, uncertainty, risk budget and portfolio state; Risk Shield remains a
separate hard action projection. A shielded invalid action must not receive an unmodified
positive reward.

Exit gate: each additional component beats its simpler comparator on untouched OOF folds,
has a positive block-bootstrap improvement interval and preserves every risk/cost gate.
Otherwise remove it from the candidate path.

### Stage G — Serving and operational hardening

- Export only safe native model formats; never load pickle/joblib from untrusted input.
- Use a checksum-addressed candidate registry with atomic activation and rollback.
- Verify offline/native/API parity from frozen fixtures.
- Add request schema versioning, authentication, rate/body/host limits and fail-closed errors.
- Add structured logs with request/run/model/data IDs and no secrets or raw licensed data.
- Monitor data freshness, feature drift, prediction/OOD drift, latency/error rate, exposure,
  turnover, drawdown and Risk Shield rejections.
- Connect the frontend to versioned read-only APIs. Simulated data must remain visibly labeled
  and must never appear as live performance.
- Build and test the non-root container from a clean checkout; run dependency, secret and
  image-vulnerability scans.

Exit gate: serving, security, monitoring, rollback, frontend integration and disaster tests
all pass in a staging environment with broker/order submission disabled.

### Stage H — Frozen candidate and one-time final evaluation

- Freeze one candidate before requesting final access.
- Record an exact, one-time authorization referencing contract/plan/candidate hashes.
- Evaluate `time_final_v2` once without tuning anything afterward.
- Revoke access and publish only aggregate, non-reconstructable metrics.

Exit gate: the sealed result passes the pre-frozen gates. A failure returns the project to
`RESEARCH_READY`; it does not authorize retuning on final data.

## 4. Quantitative acceptance gates

The checked-in source of truth is `config/v2/financial_gate.yaml`. Threshold changes require
an explicit new contract version before model selection, never after seeing results.

### Predictive stability

| Gate | Required value |
|---|---:|
| Mean Rank IC | >= 0.025 |
| ICIR | >= 0.35 |
| Positive IC periods | >= 60% |
| Rank IC confidence | 90% CI lower bound > 0 |
| OOF coverage/lineage | 100% expected keys; 0 duplicates |
| Severe timing/leakage violations | 0 |

Report Rank IC, R-squared and classification AUC where meaningful, but AUC/R-squared alone
cannot promote a model.

### Portfolio and robustness

| Gate | Required value |
|---|---:|
| Net annualized excess return | >= 2% |
| Net excess Sharpe | >= 0.50 |
| Positive time folds | >= 70% |
| Worst-fold excess Sharpe | >= -0.75 |
| Unseen-asset excess Sharpe | >= 0.30 |
| Positive asset folds | >= 4 of 5 |
| Annual one-way turnover | <= 6.0x |
| Active drawdown | <= 15% |
| Return and Sharpe at 2x cost | Both > 0 |
| Post-shield hard violations | 0 |

### Exposure and capacity

| Gate | Required value |
|---|---:|
| Maximum single-name weight | 2% |
| Maximum absolute beta, long-short | 0.10 |
| Maximum absolute/active sector deviation | 5% |
| Maximum ADV participation | 1% |
| Cost/slippage/impact parameters missing | 0 |

### Complexity gates

| Gate | Required value |
|---|---:|
| Independent experts passing | >= 2 |
| Oracle excess-Sharpe headroom | >= 0.15 |
| Oracle annual excess-return headroom | >= 1% |
| Router vs best-static OOF improvement | > 0 with positive 90% block-bootstrap lower bound |
| Online experts evaluated per route | Exactly 1 |
| RL eligibility | Deterministic baseline passes every predictive/financial/risk gate |

### Engineering and serving gates

| Gate | Required value |
|---|---:|
| Unit/integration/contract/clean-checkout CI | 100% pass |
| Offline/native/API parity | `max_abs_error <= 1e-6` |
| API p95 prediction latency in staging | <= 10 ms excluding network transit |
| Load/inference errors in verification run | 0 |
| Active artifact checksum/signature mismatch | 0; fail closed |
| Critical/high dependency or image vulnerabilities | 0 unresolved |
| Secrets or licensed raw rows in Git/logs/images | 0 |
| Container execution | non-root, health/readiness/rollback tests pass |
| Monitoring coverage | data, drift, model, latency, portfolio and risk alerts tested |
| Broker/live order capability | disabled |

## 5. Acceptance checklist and terminal status

Use only `PASS`, `FAIL` or `BLOCKED` and link machine-readable evidence.

| Required gate | Current state |
|---|---|
| V2 source credentials/sample/license audit | BLOCKED |
| Immutable full data and survivorship audit | BLOCKED |
| Frozen data/feature/target/split/gate hashes | BLOCKED |
| Point-in-time and adversarial leakage audit on real data | BLOCKED |
| Complete baseline time/asset OOF | BLOCKED |
| Predictive stability gate | BLOCKED |
| Cost/risk portfolio gate | BLOCKED |
| Router/deep/RL evidence gate | BLOCKED; conditional |
| Native serving parity and candidate registry | BLOCKED for V2 |
| API/security/monitoring/frontend staging integration | BLOCKED for V2 |
| Commercial deployment license | BLOCKED |
| One-time sealed evaluation | BLOCKED |
| Broker/live deployment | PROHIBITED |

Terminal decision rules:

```text
missing prerequisites or evidence     -> NOT_READY
reproducible research, failed alpha    -> RESEARCH_READY
all required gates pass, deploy off    -> PRODUCT_READY_BEFORE_DEPLOY
```

`PRODUCT_READY_BEFORE_DEPLOY` must not be awarded while any P0/P1 issue, required `FAIL`, or
required `BLOCKED` item remains.

## 6. Severity definitions

- **P0:** leakage/final contamination, secret exposure, unsafe artifact execution, incorrect
  orders or irrecoverable corruption. Stop immediately.
- **P1:** failed alpha/risk gate, broken lineage/reproducibility, license failure, serving
  parity/security failure. Blocks production readiness.
- **P2:** incomplete monitoring, container/staging/rollback failure, material data coverage or
  latency issue. Must resolve before deployment.
- **P3:** documentation, warning, usability or non-critical optimization issue.

## 7. Minimum next handoff

The next agent should do only the following until reviewed:

1. Run `python -m core.v2.data.source_audit` and save the report.
2. Confirm the two local provider environment values are valid.
3. Propose an exact one-table `source_sample` authorization; do not enable it silently.
4. Download and audit that sample, then relock authorization.
5. Update `PROJECT_V2.md`, `V2_EXPERIMENT_LOG.md` and this checklist with evidence.

Do not train, access either final holdout, enable router/deep/RL, publish licensed data or
claim V2 performance during this handoff.
