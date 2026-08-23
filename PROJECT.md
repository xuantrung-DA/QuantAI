# QuantAI — Project Map and Agent Handoff

This is the canonical orientation document for contributors and coding agents. Read it
before modifying the repository, then read the phase document relevant to the task.
Update this file whenever a module, contract, command, artifact, or phase status changes.

> QuantAI V1 is now frozen at its documented terminal decision. New alpha research lives
> under the independent V2 contract. Read `PROJECT_V2.md` before any V2 change; do not
> modify V1 artifacts or access `time_final` while working on V2.
> `FUTURE.md` is the canonical unfinished-work backlog and production acceptance checklist.

## 1. Mission and non-goals

QuantAI is a research platform for multi-asset quantitative trading. It combines causal
market features, compute-aware prediction routing, portfolio risk, and eventually a
reinforcement-learning portfolio policy.

The target runtime path is:

```text
Market/macro data
    -> shared causal feature store
    -> reliability-aware market/data characterization
    -> lightweight hard router
    -> load and run one selected prediction expert
    -> expected return + P(up) + uncertainty
    -> portfolio policy with explicit risk state
    -> hard Risk Shield projection
    -> target weights/orders/backtest
```

The online router is not a dense ensemble. XGBoost, LightGBM, TCN, LSTM, and Transformer
may all run offline to create out-of-fold loss labels, but online only the selected expert
is loaded and evaluated for a given asset/context.

This repository is research software, not investment advice and not yet a live-trading
system. There are currently no trained production model artifacts and no performance
claims.

## 2. Non-negotiable contracts

### Information timing

- Decision time is after close on trading day `t`.
- Features at `t` may use observations available by close `t`, never later data.
- Primary execution assumes adjusted open `t+1`.
- The horizon-`h` return exits at adjusted close `t+h`.
- Macro series use backward as-of joins with configured publication lag.
- Any learned transform is fit only inside the training fold.

### Validation

- Time split is performed on unique trading dates, not panel rows.
- Label overlap is purged and a separate embargo is applied.
- A ticker in an asset holdout fold must be absent from expert and router training.
- Router labels must come from genuinely out-of-fold expert predictions.
- `trained_until` must be strictly earlier than prediction `as_of`.
- Final test data must not tune models, thresholds, router costs, or risk limits.

### Cold start

- There is one pooled regime router, not separate old/new-ticker router models.
- Short-history local features are shrunk toward point-in-time peer priors.
- Posterior uncertainty, effective sample size, own-data weight, missingness, and OOD are
  router inputs.
- Ticker identity is audit metadata and must not be a learned router feature.

### Conditional compute

- Eligibility and selection happen from cheap specs/context before an expert is loaded.
- Routing code must never call every prediction expert online.
- A missing learned-router artifact fails closed; high OOD may use an explicit fallback.

## 3. Current phase status

> Product-readiness audit (2026-08-23): **RESEARCH_READY**. Full tree OOF is
> complete, learned-router research is evidence-gated open for h5/h20, while RL,
> model promotion, live frontend data, final holdout and deployment remain locked.
> See `docs/CV_PROJECT_METRICS.md` and `reports/product_readiness_audit.md`.

| Area | Status | Evidence |
|---|---|---|
| Data + feature foundation | Complete | Processed panel, manifest, EDA, tests |
| Router Phase 1 | Complete | Contracts, lazy registry, eligibility, hard routing |
| Router Phase 2 | Complete | Point-in-time peers, shrinkage, OOD, pseudo-IPO audit |
| Router Phase 3 | Complete, accepted | Purged/embargoed folds, asset holdout, OOF store, learned-router contracts |
| Phase 4 portfolio/risk/RL infrastructure | Complete | Risk Engine, baseline/takeover policy, Shield, reward, Gym environment |
| Frontend | Complete, accepted | Cinematic landing, animated particle network, 5-screen operations dashboard |
| Tree OOF | Complete | 660/660 jobs, 330 partitions, 216,216 OOF predictions, zero failures |
| Cost-aware h5/h20 alpha checkpoint | Complete, gate failed | 4 fixed configs, 5,008 strategy-period rows, zero hard violations; unstable excess returns keep RL locked |
| Learned router training | Complete, gate failed | Logistic + shallow LightGBM; 58,968 routed rows each; neither beats best-static |
| Native serving path | Complete, unpromoted | Exact 756-row parity, 0.228 ms p95 runtime; candidate remains inactive |
| QuantAI V2 Phase 0/1 | Ingestion-ready, source-blocked | Three provider adapters, PIT joins, immutable manifests, schemas, target/transforms and exact download gate; credentialed sample still required |
| Deep expert training | Deferred | Begins only after tree checkpoint and specialized sequence-data review |
| Further expert/router/RL training | Locked | Authorization disabled after tree pilot; full OOF/deep/router/RL/final holdout untouched |

Latest verified state: 87 Python tests and 5 frontend tests passed. Phase-3 audit used 8,194 trading dates and 26
symbols, produced 57 time folds and 5 asset folds with zero leakage/overlap violations.
Phase-4 audit passed with a PSD cold-start covariance, zero RL takeover for a ten-day
asset, no hard post-shield violations, and no training performed.
Frontend production build and four component tests pass; visual QA covers 1920px landing,
1440px Router Inspector, and 500px mobile Portfolio. The frontend is accepted and all UI
data remains simulated. The 12-job XGBoost/LightGBM tree pilot completed on `time_054 ×
asset_000`: six valid OOF partitions, 4,536 rows, 12 checksum-valid artifacts and zero
failed jobs. Preliminary h20 signal is strongest; these are one-fold research results, not
production claims. Authorization was relocked after completion.

## 4. Data inventory

### Raw data

- `data/raw/market/`: 26 US-listed ETF daily OHLCV/adjusted-close files.
- `data/raw/corporate_actions/`: split/dividend files for the same assets.
- `data/raw/macro/`: 7 FRED series: VIXCLS, DFF, DGS2, DGS10, T10Y2Y, BAA10Y,
  and DTWEXBGS.
- `data/catalog.csv`: human-readable source catalog.
- `data/phase1_manifest.json`: source URLs, coverage, row counts, and checksums.
- `data/scripts/download_phase1.py`: reproducible Phase-1 downloader.

### Processed data

- `data/processed/model_panel.parquet`: model-ready panel; 149,901 rows, 145 columns,
  124 numeric features, 12 targets, and 26 symbols at the current snapshot.
- `data/processed/feature_manifest.json`: schema, feature/target lists, timing contract,
  versions, coverage, and checksum.
- `data/README.md`: data layout and download notes.

Large raw/processed artifacts are data products. Do not overwrite raw inputs. Rebuild the
processed panel through the pipeline and preserve manifest lineage.

## 5. Configuration files

- `config/pipeline.yaml`: raw paths, macro release lags, feature windows, horizons,
  transaction-cost buffer, processed output, and EDA settings.
- `config/router.yaml`: Phase-1 expert specs and deterministic rule-router settings. All
  five planned experts remain disabled until valid artifacts exist.
- `config/cold_start.yaml`: cold-start feature windows/minimum observations/prior strength,
  peer embedding fields, hierarchy penalties, and pseudo-IPO ages.
- `config/universe.yaml`: point-in-time metadata intervals for the 26 assets.
- `config/validation.yaml`: purged walk-forward and deterministic asset-holdout settings.
- `config/learned_router.yaml`: future cost-aware learned-router penalties, hysteresis,
  OOD fallback, plus `enabled: false` and `training_deferred: true`.
- `config/phase4.yaml`: covariance shrinkage/risk-budget settings, shield constraints,
  conservative-to-RL takeover schedule, and reward penalties. Training remains deferred.
- `config/backtest.yaml`: fixed h5/h20 cost, execution, turnover, active-tilt and
  alpha/RL acceptance gates. It cannot authorize training or final-holdout access.
- `config/router_training.yaml`, `router_training_nonlinear.yaml`: research-only
  time/asset-held-out router training contracts; promotion and final holdout disabled.
- `config/serving.yaml`, `serving.production.yaml`: local and fail-closed production
  API/security settings. Broker execution is always disabled.
- `config/training.yaml`: prediction targets/features, expert hyperparameter baselines,
  recent OOF/final-holdout policy, runtime limits, retention and acceptance metrics. It is
  immutable with respect to approval state.
- `config/training_authorization.yaml`: mutable stage/plan/job-bound approval interlock;
  currently disabled with no approval reference and no final-holdout permission.

## 6. Source-code map

### Foundation

- `core/config.py`: resolves project-relative paths and loads main pipeline settings.
- `core/features.py`: causal feature and executable-label construction.
- `core/preprocess.py`: raw validation, feature pipeline, Parquet/manifest writing, CLI.
- `core/datasets.py`: tabular adapter, train-only standardizer, and causal sequence dataset.
- `core/eda.py`: statistical diagnostics, plots, artifact tables, and HTML EDA report.

### Prediction expert boundary — `core/experts/`

- `base.py`: immutable `ExpertInput`/`ExpertPrediction` and runtime-checkable expert protocol.
- `specs.py`: immutable cheap `ExpertSpec` and YAML spec loader.
- `registry.py`: thread-safe lazy factory registry; the selected expert alone is loaded.
- `__init__.py`: public expert exports.

No trained production artifact exists. Concrete XGBoost/LightGBM trainers and a combined
tree artifact inference adapter are implemented but remain locked. TCN/LSTM/Transformer
training is deferred to the later sequence-data checkpoint.

### Pre-training checkpoint — `core/training/`

- `types.py`: typed training/model/config contracts and validation.
- `gate.py`: requires both an execution request and an enabled config with approval
  reference before any future trainer can run.
- `contracts.py`: swappable fold-trainer request/result protocol.
- `context.py`: shared immutable plan and selected-column panel loading.
- `data.py`: resolves job IDs into strict train/validation/held-asset test partitions.
- `metrics.py`: regression/classification metrics, validation-only Platt calibration and
  volatility-scaled residual uncertainty.
- `tree.py`: concrete XGBoost/LightGBM regression and classification fold trainers with
  deterministic seeds and validation early stopping.
- `artifacts.py`: atomic joblib/Parquet bundles, checksums and load contracts.
- `ledger.py`: WAL SQLite job state, idempotent resume and bounded retries.
- `oof.py`: objective-pair assembly into partitioned, schema-validated router OOF data.
- `reporting.py`: per-model/objective/horizon metric and naive-baseline stage reports.
- `lineage.py`: data/config/source hashes, deterministic run IDs and artifact manifests.
- `reproducibility.py`: centralized Python/NumPy/PyTorch deterministic seed setup.
- `plan.py`: builds deterministic expert/objective/horizon × time/asset jobs while excluding
  the sealed final fold; exposes the tree-pilot subset.
- `preflight.py`: read-only panel/checksum/schema/leakage/dependency/GPU/disk audit and
  review-artifact writer. It never calls `.fit()`.
- `readiness.py`: no-fit real-panel materialization plus fake ledger/artifact/OOF/reporting
  round-trip; emits `TRAIN_READY_LOCKED` only when every tree-pilot contract passes.
- `runner.py`: dry-run by default; executable tree stages require exact stage, plan hash,
  maximum job count and explicit approval.
- `core/experts/tree_artifact.py`: combines paired regression/binary bundles into the
  standard `ExpertPrediction` inference contract.

### Router Phase 1 — `core/router/`

- `types.py`: query, data availability, eligibility, decision, and outcome contracts.
- `config.py`: Phase-1 router configuration loader.
- `eligibility.py`: checks enabled state, horizon, history, feature availability, data
  quality, latency/compute budgets, and training timestamp.
- `selection.py`: deterministic cost-aware top-1 baseline.
- `router.py`: `UnifiedRouter` composition without expert inference.
- `feature_provider.py`: causal as-of panel access and feature views.
- `orchestrator.py`: route first, then load/predict with only the selected expert.
- `audit.py`: routing/prediction audit sinks.

### Router Phase 2 cold start — `core/router/`

- `metadata.py`: point-in-time `AssetMetadata` store with interval validation.
- `cold_start_config.py`: typed cold-start and peer settings.
- `cold_start_types.py`: local estimate, embedding, peer, prior, posterior, and context types.
- `cold_features.py`: causal short-history regime/liquidity/dependence estimation.
- `embedding.py`: cross-sectional categorical/numeric embedding with missing indicators.
- `peers.py`: hierarchical peers and weighted peer priors; target is excluded.
- `shrinkage.py`: feature-specific empirical-Bayes/reliability shrinkage.
- `cold_start.py`: full context builder and pseudo-IPO simulator.
- `cold_start_audit.py`: full-universe Phase-2 invariant audit CLI.

### Router Phase 3 — `core/router/`, `core/validation/`, `core/predictions/`

- `router_context.py`: flattens Phase-2 posterior/reliability into learned-router input;
  explicitly prohibits symbol as a feature.
- `performance.py`: conditional expert-performance protocol, fail-closed unfitted object,
  and mock-only static predictor.
- `learned_config.py`: learned-router config types/loader.
- `learned_selection.py`: conditional-loss + uncertainty + latency + compute + switching
  scoring, OOD fallback, and hysteresis.
- `learned_router.py`: eligibility + performance estimation + top-1 selection composition.
- `training.py`: pooled logistic/shallow-LightGBM router training with strictly prior
  time folds, excluded evaluation asset fold, native JSON artifacts and routed OOF audit.
- `core/validation/types.py`: validation settings and immutable time-fold contract.
- `core/validation/purged_walk_forward.py`: trading-date purge/embargo splitter and audit.
- `core/validation/asset_holdout.py`: deterministic symbol/group holdout.
- `core/validation/phase3_audit.py`: real-panel split audit plus mock-only OOF/router checks.
- `core/predictions/oof_store.py`: validated atomic Parquet OOF prediction/loss store with
  complete model/fold/data lineage.

### Phase 4 portfolio/risk/RL — `core/portfolio/`, `core/risk/`, `core/rl/`

- `core/phase4_config.py`: typed loader for all Phase-4 settings.
- `core/portfolio/types.py`: forecast, portfolio state, policy input/output, and swappable
  `PortfolioPolicy` protocol.
- `core/portfolio/policies.py`: conservative inverse-volatility policy, fail-closed
  untrained RL policy, test double, and per-asset smooth RL takeover.
- `core/risk/types.py`: independent Risk Engine/Shield request, state, constraint, result,
  violation, and audit contracts.
- `core/risk/engine.py`: causal pairwise/factor-prior covariance shrinkage, PSD projection,
  regime/drawdown/volatility state, and dynamic risk budget.
- `core/risk/shield.py`: convex target-weight projection; cvxpy preferred, SciPy supported;
  operational relaxation and all-cash emergency paths are explicit and audited.
- `core/risk/phase4_audit.py`: untrained synthetic cold-start/RL/risk integration audit.
- `core/rl/reward.py`: risk-aware reward and full component breakdown; penalizes raw
  violations plus shield intervention to prevent reward hacking.
- `core/rl/environment.py`: Gymnasium environment that always executes projected actions.

### Cost-aware OOF portfolio evaluation — `core/backtest/`

- `portfolio.py`: legacy h1 daily-liquidation benchmark retained for lineage.
- `cost_aware.py`: h5/h20 adjusted-open holding-period simulator with drift-aware
  turnover, no-trade band, turnover cap, ADV impact, terminal liquidation, forecast
  tilts, fold stability and fail-closed alpha/RL gates.

### Native serving and API — `core/serving/`, `core/api/`

- `registry.py`: checksum/status/format validation; joblib is rejected.
- `export_tree.py`: converts research bundles to native LightGBM text/XGBoost JSON,
  metadata and a non-active candidate registry.
- `native_tree.py`: native prediction runtime with target inverse-scaling, calibration
  and uncertainty contracts.
- `parity.py`, `load_audit.py`: real-row native parity and latency/error audits.
- `core/api/app.py`: fail-closed FastAPI inference, causal request checks, authentication,
  trusted hosts, CORS, request/rate limits, health and metrics; no broker endpoints.

### Frontend — `frontend/`

- `package.json`: React/Vite/Vitest dependencies and dev/build/test scripts.
- `package-lock.json`: exact npm dependency resolution; keep it committed with package changes.
- `vite.config.ts`: React build and jsdom test configuration.
- `tsconfig*.json`: strict browser and tooling TypeScript projects.
- `index.html`: app entry metadata and display/body/monospace font loading.
- `src/main.tsx`: React root and global style entry.
- `src/api/client.ts`: typed read-only backend system-status integration.
- `src/app/App.tsx`: dependency-free history routing between landing and dashboard.
- `src/app/DashboardShell.tsx`: responsive navigation, status header and curved pipeline.
- `src/contracts/index.ts`: frontend types mirroring portfolio/router/risk/RL semantics.
- `src/data/fixtures.ts`: clearly labeled simulated research fixtures; not live data.
- `src/components/visual/ParticlePriceNetwork.tsx`: animated Canvas price/data network,
  resize/DPR/visibility/reduced-motion controls.
- `src/components/charts/Sparkline.tsx`: reusable gradient SVG sparkline.
- `src/components/ui/`: glass panel, metric card and panel-heading primitives.
- `src/components/dashboard/PageIntro.tsx`: shared dashboard page heading.
- `src/pages/LandingPage.tsx`: cinematic product entry.
- `src/pages/PortfolioPage.tsx`: portfolio summary, curve, allocation and positions.
- `src/pages/RouterInspectorPage.tsx`: causal top-1 routing and posterior diagnostics.
- `src/pages/ExpertPerformancePage.tsx`: offline OOF performance/calibration UI.
- `src/pages/RiskMonitorPage.tsx`: covariance, cold-start risk and shield log UI.
- `src/pages/RLDiagnosticsPage.tsx`: action projection, reward and takeover UI.
- `src/styles/tokens.css`: canonical frontend design tokens.
- `src/styles/global.css`: typography, glass primitives, focus and reduced motion.
- `src/styles/landing.css`: hero composition and responsive landing.
- `src/styles/dashboard.css`: shell, all dashboard panels and responsive behavior.
- `src/app/App.test.tsx`, `src/test/setup.ts`: navigation/semantic UI tests and jsdom setup.
- `README.md`: frontend-local commands and data-state warning.

## 7. Reports and documentation

- `ABOUT.md`: project-facing overview, setup, data/features, and roadmap.
- `PROJECT.md`: this agent/contributor handoff and canonical file map.
- `docs/phase1-router.md`: Phase-1 architecture and acceptance details.
- `docs/phase2-cold-start.md`: cold-start estimators, peer transfer, and audits.
- `docs/phase3-validation-router.md`: leakage-safe folds, OOF contract, learned-router shell.
- `docs/phase4-portfolio-risk-rl.md`: explicit Policy/Risk/Shield flow, cold-start risk,
  smooth policy takeover, reward, environment, and emergency behavior.
- `docs/phase5-cost-aware-alpha.md`: h5/h20 execution methodology, fixed experiment
  matrix, verified results and the failed alpha/RL promotion decision.
- `docs/router-training-results.md`: dual-router protocol, results and failed gate.
- `docs/production-readiness-implementation.md`: native runtime, API, frontend, lock,
  container and CI evidence/blockers.
- `docs/frontend-cinematic-dashboard.md`: frontend visual system, screen map, commands and QA.
- `docs/pre-training-runbook.md`: frozen feature/split contracts, staged execution order,
  acceptance gates and the exact scope of the requested next approval.
- `docs/tree-pilot-results.md`: integrity audit, pilot classification/regression results,
  calibration/uncertainty findings, limitations and next review questions.
- `reports/eda/report.html`: main EDA report; sibling artifacts contain diagnostics/plots.
- `reports/router/phase2_summary.json`: Phase-2 audit summary.
- `reports/router/phase2_cold_start_audit.csv`: per-symbol/age/feature shrinkage audit.
- `reports/router/phase3_summary.json`: Phase-3 acceptance summary.
- `reports/router/phase3_split_audit.csv`: per-fold time-boundary audit.
- `reports/risk/phase4_summary.json`: Phase-4 integration acceptance summary.
- `reports/risk/phase4_covariance_audit.csv`: synthetic cold-start covariance audit matrix.
- `reports/frontend-landing.png`, `frontend-dashboard.png`, `frontend-mobile.png`: generated
  local visual-QA screenshots (ignored from version control).
- `reports/pre_training/preflight_report.json`: current `READY_FOR_REVIEW` data/compute/
  dependency/storage audit; explicitly records `training_invoked: false`.
- `reports/pre_training/train_readiness_report.json`: authoritative tree-pilot readiness,
  exact plan hash and approval contract; records zero fitted estimators.
- `reports/pre_training/feature_contract.json`: exact 122-feature policy and hashes.
- `reports/pre_training/fold_manifest.json`: 11 research folds, sealed final fold, and five
  whole-asset partitions.
- `reports/pre_training/training_jobs.csv`: 1,155 deterministic jobs; 12 are tree pilot jobs.
- `reports/training/39adfa4c85c1c389/tree_pilot_report.json`: actual metrics, naive-baseline
  comparisons and `auto_promoted: false` for the completed pilot.
- `artifacts/training/39adfa4c85c1c389/`: 12 checksum-valid fold model bundles, predictions,
  lineage manifests and the completed SQLite ledger.
- `artifacts/oof/39adfa4c85c1c389/expert_oof.parquet`: paired XGBoost/LightGBM pilot OOF data;
  4,536 rows with no duplicate keys.
- `reports/backtest/01fc9a3eb5e91a27/cost_aware.json`: full-OOF h5/h20
  transaction-cost, benchmark, stability and promotion-gate report.
- `reports/backtest/01fc9a3eb5e91a27/cost_aware_periods.parquet`: 5,008 auditable
  strategy-period observations across four fixed configurations.
- `artifacts/router/01fc9a3eb5e91a27[_nonlinear]/`: 90 native router artifacts,
  58,968 routed OOF rows and per-row routing decisions per candidate.
- `reports/serving/native_parity.json`: exact native/research parity over 756 OOF rows.
- `reports/serving/load_audit.json`: 1,000-call local latency and error audit.
- `reports/product_readiness_terminal.json`: machine-readable terminal PASS/FAIL/
  BLOCKED decision and non-actions.

## 8. Test map

- `tests/test_features.py`: feature/target causality and formula behavior.
- `tests/test_preprocess.py`: raw validation and preprocessing contracts.
- `tests/test_router_phase1.py`: registry, eligibility, routing, route-before-load behavior.
- `tests/test_router_phase2.py`: metadata, peers, shrinkage, OOD, pseudo-IPO behavior.
- `tests/test_phase3_validation.py`: purge/embargo and asset/group holdout invariants.
- `tests/test_phase3_oof.py`: OOF schema, loss, duplicate/future lineage, Parquet round-trip.
- `tests/test_phase3_router.py`: reliability inputs, fail-closed state, OOD, hysteresis,
  top-1 selection without expert loading.
- `tests/test_phase4_risk.py`: causal data checks, factor shrinkage/PSD, and stress budget.
- `tests/test_phase4_policy_shield_rl.py`: baseline/takeover, fail-closed RL, projection,
  reward-hacking defense, and Gymnasium step behavior.
- `tests/test_training_preflight.py`: dual training interlock, deterministic jobs, target
  exclusion, fold materialization, metric/uncertainty contracts, fake OOF round-trip and
  full read-only readiness.
- `tests/test_tree_artifact_expert.py`: paired tree artifact loading and standard inference.
- `tests/test_evaluation.py`: OOF stability/router benchmarks plus legacy and
  multi-period cost-aware portfolio contracts.
- `tests/test_router_training.py`: synthetic time/asset holdout, routing and native
  artifact contracts.
- `tests/test_api_serving.py`: fail-closed registry, native parity and active-registry
  API inference contract using synthetic artifacts.
- `frontend/src/app/App.test.tsx`: landing truth labels, dashboard navigation, conditional
  compute semantics, and explicit untrained-RL state.

## 9. Commands

```powershell
# Install and verify
python -m pip install -r requirements.txt
python -m pytest -q
python -m compileall -q core

# Download/rebuild data (network required for download)
python data/scripts/download_phase1.py
python -m core.preprocess --config config/pipeline.yaml --with-eda

# EDA and architecture audits
python -m core.eda --config config/pipeline.yaml
python -m core.router.cold_start_audit --symbols ALL
python -m core.validation.phase3_audit
python -m core.risk.phase4_audit

# Sealed-safe full-OOF cost-aware evaluation (never trains a model)
python -m core.backtest.cost_aware --oof artifacts/oof/01fc9a3eb5e91a27/expert_oof.parquet --panel data/processed/research_panel.parquet --config config/backtest.yaml --plan-sha256 01fc9a3eb5e91a27f5d8fdfaf0b88885fddbb377bb7dfabbc79612e0f9becbc2 --output reports/backtest/01fc9a3eb5e91a27/cost_aware.json

# Research-only router evaluation; writes routed OOF, never promotes
python -m core.router.training --oof artifacts/oof/01fc9a3eb5e91a27/expert_oof.parquet --config config/router_training_nonlinear.yaml --plan-sha256 01fc9a3eb5e91a27f5d8fdfaf0b88885fddbb377bb7dfabbc79612e0f9becbc2 --output-root artifacts/router/01fc9a3eb5e91a27_nonlinear

# Native runtime audits
python -m core.serving.parity --help
python -m core.serving.load_audit --help

# Pre-training/readiness review only (never fits a model)
python -m core.training.preflight
python -m core.training.readiness
python -m core.training.runner --stage tree_pilot

# Frontend
cd frontend
npm.cmd install
npm.cmd run dev
npm.cmd run test
npm.cmd run build

# Container definition (requires a running Docker Linux engine)
docker build -t quantai-api:local .
```

## 10. Dependency intent

- pandas/numpy/scipy/pyarrow: panel, numerical work, Parquet.
- scikit-learn/statsmodels: classical ML, shrinkage/validation/statistical EDA.
- xgboost/lightgbm: future tree experts.
- PyTorch: future TCN/LSTM/Transformer and custom RL components.
- cvxpy: deterministic portfolio/risk projection work.
- gymnasium/stable-baselines3: future RL environment/policy training.
- pytest: contract and regression tests.
- `requirements-serving.lock`: exact 17-package native API dependency closure.
- `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`: non-root image and
  Python/frontend/container verification contracts. Local build awaits Docker engine.

Dependencies being present does not mean their models have been trained.

## 11. Safe continuation rules for another agent

1. Read this file and the active phase document before editing.
2. Preserve timing, holdout, OOF lineage, cold-start, and conditional-compute contracts.
3. Do not enable experts or learned routing without real artifacts and walk-forward audits.
4. Do not report mock/smoke results as financial performance.
5. Keep Portfolio Policy, Risk Engine, and Risk Shield independently testable.
6. Risk-aware reward may guide RL, but hard leverage/position/liquidity constraints belong
   to the final shield and must remain enforceable outside the policy.
7. Any shield intervention must be returned as structured audit data so reward calculation
   can penalize proposed violations and avoid reward hacking.
8. Update this file, the active phase document, configs, and tests together when contracts
   change.
9. Do not enable `config/training_authorization.yaml`, populate its approval fields, execute
   a stage, or evaluate the latest-date-anchored `time_final` fold without a new explicit
   user authorization matching the current readiness plan hash.
