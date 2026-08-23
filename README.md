<div align="center">

# QuantAI

### Leakage-safe cross-sectional Quant ML research and deployment platform

*Testing whether predictive signals survive temporal, unseen-asset, transaction-cost,*  
*risk and excess-alpha evaluation before model promotion.*

[![CI](https://github.com/xuantrung-DA/QuantAI/actions/workflows/ci.yml/badge.svg)](https://github.com/xuantrung-DA/QuantAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-4E9EF0?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-8B7FE8?logo=react&logoColor=white)
![Research](https://img.shields.io/badge/V1-RESEARCH__READY-F2A93C)
![V2](https://img.shields.io/badge/V2-DATA__CONTRACT-9BA3B0)
![Live Trading](https://img.shields.io/badge/Live%20Trading-DISABLED-critical)

[Architecture](#architecture) · [Verified evidence](#verified-engineering-evidence) · [V2](#quantai-v2-alpha-first-research) · [Run locally](#run-locally)

</div>

![QuantAI cinematic research dashboard](reports/frontend-landing.png)

> [!IMPORTANT]
> QuantAI is research software, not investment advice and not a live trading system.
> V1 produced useful classification signal but failed the stable excess-alpha gate. The
> project deliberately blocked model promotion and RL instead of presenting market exposure
> as AI-generated alpha.

## Recruiter TL;DR

QuantAI demonstrates an end-to-end Quant/ML engineering workflow: causal feature timing,
physically sealed holdouts, purged walk-forward validation, unseen-asset testing,
deterministic distributed-style job lineage, calibrated tree models, cost-aware portfolio
simulation, risk projection, safe native serving, FastAPI, React/TypeScript and CI.

| Verified engineering evidence | Result |
|---|---:|
| Source panel | **149,901 rows × 145 columns** |
| Leakage-isolated research panel | **143,219 rows, 122 numeric features** |
| Physically sealed final holdout | **6,682 rows** |
| Deterministic tree OOF jobs | **660 / 660 completed, 0 failed** |
| Out-of-fold predictions | **216,216** |
| Serving-eligible artifacts | **649 / 660** |
| Cost-aware strategy periods | **5,008** |
| Post-shield hard violations | **0** |
| Native parity | **0.0 max absolute difference on 756 OOF rows** |
| Native inference | **0.228 ms p95; ~6,448 predictions/s** |
| Automated verification | **87 Python + 5 frontend tests** |

All numbers above are linked to checksum-addressed local reports and summarized in
[`docs/CV_PROJECT_METRICS.md`](docs/CV_PROJECT_METRICS.md). They are OOF research and
engineering metrics—not final-holdout or live-trading claims.

## Architecture

```mermaid
flowchart LR
    A[Point-in-time data] --> B[Feature store]
    B --> C[Cross-sectional characterization]
    C --> D[Prediction experts]
    D --> E[Residual alpha / rank]
    E --> F[Portfolio policy]
    B --> G[Risk engine]
    G --> F
    F --> H[Risk Shield]
    H --> I[Cost-aware backtest]
    I --> J{Financial gate}
    J -- FAIL --> K[Research artifact only]
    J -- PASS --> L[Native candidate registry]
    L --> M[Read-only API]
```

The production path fails closed. No model becomes active merely because training succeeds.
It must pass predictive stability, unseen assets, cost sensitivity, fold robustness and hard
risk constraints.

## Why V2 exists

V1 predicted raw future returns over 26 liquid ETFs. Its strongest portfolio achieved a net
Sharpe of **1.128**, but only **0.086 excess Sharpe** versus equal weight, **63.64%** positive
excess folds and a **-1.142** worst-fold excess Sharpe. The correct conclusion was that most
apparent performance came from market exposure.

```text
V1 status   = RESEARCH_READY
V1 decision = stop_promotion_current_model_data_contract
alpha gate  = FAIL
router      = FAIL
RL          = BLOCKED
```

That negative result is retained as evidence of research discipline, not hidden.

## QuantAI V2: alpha-first research

V2 is an independent data/signal/target contract:

```text
historical equity universe
    → point-in-time fundamentals + filing events + prices
    → date-local cross-sectional features
    → sector-relative rank / beta-residual targets
    → time + unseen-asset OOF
    → beta/sector-controlled portfolios
    → 0.5× / 1× / 2× cost stress
    → frozen financial promotion gate
```

Current V2 status:

| Gate | Status |
|---|---|
| V1 reproducibility boundary | **PASS** |
| V2 namespace and typed source contract | **PASS** |
| PIT/future-join adversarial tests | **PASS** |
| Immutable snapshots, schemas and download gate | **PASS (synthetic fixtures)** |
| Execution-aligned targets and date-local transforms | **PASS (synthetic fixtures)** |
| Training authorization | **LOCKED** |
| `time_final_v2` | **NOT CREATED / NOT ACCESSED** |
| Data-provider configuration | **BLOCKED — `SHARADAR_API_KEY` + `SEC_USER_AGENT` required** |
| Commercial deployment license | **BLOCKED** |
| V2 model/portfolio performance | **NOT RUN** |

See [`PROJECT_V2.md`](PROJECT_V2.md), [`V2_DATA_CONTRACT.md`](V2_DATA_CONTRACT.md) and
[`V2_RESEARCH_PLAN.md`](V2_RESEARCH_PLAN.md). The remaining execution backlog and exact
production acceptance gates are maintained in [`FUTURE.md`](FUTURE.md).

## Research contracts

- Decision after close `t`; execution at adjusted open `t+1`.
- Fundamentals become visible from their filing/publication availability, never fiscal end.
- Date-only releases receive a conservative next-trading-session delay.
- Historical membership and permanent asset IDs prevent current-ticker lookback bias.
- Folds operate on unique trading dates with horizon-aware purge and separate embargo.
- An asset holdout is absent from training across its entire history.
- Cross-sectional ranks are calculated within one decision date only.
- Final test data cannot tune features, models, thresholds, costs or constraints.
- Router, deep learning and RL must earn separate authorization from alpha evidence.

## Repository map

```text
core/
  training/       deterministic V1 plans, jobs, artifacts and OOF lineage
  validation/     purge/embargo, asset holdout and final isolation
  backtest/       execution-aligned cost-aware simulation
  risk/           covariance, risk budget and hard Risk Shield
  serving/        checksum registry and native XGBoost/LightGBM runtime
  api/            fail-closed FastAPI control plane
  v2/data/        V2 contracts, adapters, snapshots, schemas and download gate
  v2/features/    date-local cross-sectional transforms
  v2/targets.py   execution-aligned residual/relative targets
config/v2/        isolated V2 data/feature/target/model/gate contracts
frontend/         React + TypeScript research dashboard
tests/v2/         V2 contract and adversarial leakage tests
reports/          machine-readable audit evidence
```

Read [`PROJECT.md`](PROJECT.md) for the complete V1 handoff and
[`PROJECT_V2.md`](PROJECT_V2.md) before modifying V2.

## Run locally

```powershell
git clone https://github.com/xuantrung-DA/QuantAI.git
cd QuantAI

python -m pip install -r requirements.txt
python -m pytest -m "not real_data" -q
python -m compileall -q core

# V2 Phase-1 audit: no download, no training
python -m core.v2.data.source_audit

# Frontend
cd frontend
npm ci
npm test
npm run build
```

To inspect the source contract, copy `.env.example` to a local `.env`, but never commit an
API key. A sample download additionally requires exact approval in
`config/v2/data_download_authorization.yaml`; network download and training remain disabled
in checked-in V2 configuration.

## Tech stack

| Layer | Technologies |
|---|---|
| Data/research | Python, pandas, NumPy, SciPy, PyArrow, statsmodels |
| ML | scikit-learn, XGBoost, LightGBM, PyTorch |
| Validation | purged walk-forward, unseen assets, OOF lineage, block bootstrap |
| Portfolio/risk | cost/impact simulator, covariance shrinkage, cvxpy/SciPy shield |
| Serving | native model formats, FastAPI, Pydantic, checksum registry |
| Frontend | React, TypeScript, Vite, Vitest |
| Delivery | exact serving lock, non-root Dockerfile, GitHub Actions |

## Scientific outcome policy

Both outcomes are valid:

```text
PASS → evidence-backed candidate may enter controlled promotion review
FAIL → publish what failed and stop the current information contract
```

QuantAI will not claim a profitable system, market-beating AI or production-ready trading
strategy unless sealed out-of-sample evidence genuinely supports it.
