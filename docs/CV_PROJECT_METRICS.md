# QuantAI — verified CV metrics

Last verified: 2026-08-23. Every number below comes from a checksum-addressed
artifact or an executable test. These are research results, not live-trading or
final-holdout performance claims.

## CV-ready engineering bullets

- Built a leakage-safe multi-asset ML platform over **26 ETFs**, transforming a
  **149,901-row / 145-column** source panel into a physically isolated
  **143,219-row** research set with **122 selected numeric features** and 12
  targets; sealed **6,682 final-holdout rows** and redacted **6,240 target cells**
  whose label windows could cross the boundary.
- Orchestrated **660 deterministic XGBoost/LightGBM fold jobs** across **11 time
  folds × 5 unseen-asset folds × 3 horizons × 2 objectives**, completing
  **660/660 with 0 failures** and producing **330 checksum-valid partitions / 
  216,216 OOF predictions**.
- Reworked regression conditioning and calibration lineage: XGBoost h5 moved
  from the original constant iteration-0 pilot to a median **83 selected trees**
  over 55 full-OOF jobs; all constant outputs are explicitly ineligible for
  serving. Across all jobs, **649/660 artifacts are serving-eligible**, 11 are
  fail-closed, and Platt calibration was selected on calibration-only data for
  **78 binary jobs**.
- Implemented stability analysis over **55 fold-cells per model/horizon** with
  1,000-sample clustered confidence intervals, plus asset, symbol and fixed
  causal-regime slices. Examples: LightGBM h1 fold-mean AUC **0.5870**
  (95% CI **0.5665–0.6084**, 80.0% fold-cells >0.5); XGBoost h5 fold-mean AUC
  **0.5683** (95% CI **0.5536–0.5837**, 90.9% >0.5) and Rank IC **0.0408**
  (95% CI **0.0160–0.0739**).
- Quantified router research headroom using strictly walk-forward selection over
  **10 evaluation time folds**: h5 oracle loss headroom **6.88% regression / 
  6.81% binary**, h20 **11.67% / 9.71%**, with each tree expert winning at least
  45% of row-level oracle decisions. This opens learned-router research only;
  the oracle is explicitly unattainable and is not a performance claim.
- Trained and audited logistic and shallow-LightGBM hard routers over **58,968
  routed OOF rows each**, using **9 future time folds × 5 unseen-asset folds**
  and 29 ticker-free causal context features. The stronger nonlinear router
  improved only 22.22%/44.44% of h5/h20 folds and underperformed best-static
  loss by 0.010%/0.058%, so promotion failed closed instead of converting oracle
  headroom into an unsupported claim.
- Built both a **1,386-day** legacy OOF simulator and an execution-aligned h5/h20
  engine with drift-aware holdings, no-trade bands, turnover caps, terminal
  liquidation and square-root ADV impact. Four fixed configurations produced
  **5,008 auditable strategy-period rows** with **0 post-shield hard
  violations**, cutting modeled daily costs by more than **97%** from the h1
  daily-liquidation reference. After fixing turnover/no-trade interactions, the
  best absolute net Sharpe was **1.128**, but excess Sharpe versus equal weight
  was only **0.086** with a **-1.142** worst
  excess-fold Sharpe, so alpha and RL promotion correctly remained locked.
- Added a fail-closed FastAPI control plane and safe native tree runtime with
  checksum registry, causal request validation, API key, trusted hosts, rate/
  body limits and metrics. Native LightGBM parity was exact on **756 real OOF
  rows**; a **1,000-prediction** load audit recorded **0 errors**, **0.228 ms p95**
  latency and approximately **6,448 predictions/s**. The artifact remains a
  non-active candidate because alpha gates failed.
- Verification after extending the isolated V2 ingestion/target foundation: **87 Python
  tests + 5 frontend tests pass**; React production
  build contains 47 transformed modules and a **231.53 kB JS bundle
  (72.61 kB gzip)**. Added an exact **17-package** serving lock, non-root
  Dockerfile and three-job CI workflow.

## Evidence locations

- Full OOF manifest: `artifacts/oof/01fc9a3eb5e91a27/expert_oof.manifest.json`
- Full training report: `reports/training/01fc9a3eb5e91a27/tree_oof_report.json`
- Stability: `reports/evaluation/01fc9a3eb5e91a27/stability.json`
- Router/naive benchmarks: `reports/evaluation/01fc9a3eb5e91a27/benchmarks.json`
- Cost-aware backtest: `reports/backtest/01fc9a3eb5e91a27/portfolio.json`
- Multi-period cost-aware checkpoint: `reports/backtest/01fc9a3eb5e91a27/cost_aware.json`
- Learned router: `artifacts/router/01fc9a3eb5e91a27_nonlinear/router_report.json`
- Native parity/load: `reports/serving/native_parity.json`, `reports/serving/load_audit.json`

## Honest interpretation

Classification ranking is the strongest current evidence. Regression R² is
negative on most fold-cells and excess portfolio performance is not stable enough
for promotion despite positive aggregate after-cost returns. Deep
experts and RL therefore remain locked. The strongest CV story is production ML
engineering, leakage control, OOF lineage, evaluation discipline and risk-aware
failure handling—not claimed alpha.
