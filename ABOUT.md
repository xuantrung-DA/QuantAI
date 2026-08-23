# QuantAI

> **V2 update:** QuantAI V1 is frozen at `RESEARCH_READY` with model promotion
> correctly blocked by unstable excess alpha. QuantAI V2 now has an independent
> cross-sectional alpha data contract, three bounded provider adapters, immutable
> snapshots, fail-closed download authorization, point-in-time targets and adversarial
> leakage tests. V2 training has not started; its credentialed real-data sample,
> commercial data license and sealed final evaluation remain blocked. Start with
> `README.md` and `PROJECT_V2.md` for the current direction.

Current verified status (2026-08-23): **RESEARCH_READY**. The full tree stage
completed 660/660 deterministic jobs and 216,216 OOF predictions without using
the physically sealed final holdout. CV-safe metrics and limitations are in
`docs/CV_PROJECT_METRICS.md`; product gates are in
`reports/product_readiness_audit.md`.

The latest cost-aware checkpoint evaluates fixed h5/h20 strategies with real
multi-period holdings. Modeled daily costs fell by more than 97% and aggregate
net returns became positive, but excess performance versus equal weight was not
stable across time folds. Alpha promotion, learned-router production use and RL
training therefore remain locked. See `docs/phase5-cost-aware-alpha.md`.

Both logistic and shallow-LightGBM routers were subsequently trained under
strict time/asset holdouts. Neither beat the best-static expert. The native API
runtime, frontend status integration, serving lock, container and CI contracts
are implemented, but the exact-parity model artifact remains a non-active
candidate. See `docs/router-training-results.md` and
`docs/production-readiness-implementation.md`.

QuantAI là một research platform cho giao dịch định lượng đa tài sản, kết hợp
prediction models, risk modeling, compute-aware model routing và reinforcement
learning. Mục tiêu không phải chỉ dự đoán giá, mà xây một pipeline có thể audit,
backtest và mở rộng thành portfolio decision system ổn định.

> Dự án phục vụ nghiên cứu và portfolio kỹ thuật, không phải khuyến nghị đầu tư.

## Kiến trúc mục tiêu

```text
Market Data
    │
    ▼
Shared Feature Store
    ├──────────────► Market Risk Engine
    │
    ▼
Cheap Market/Data Characterization
    │
    ▼
Hard Lightweight Router
    │  chọn chính xác một expert cho mỗi asset/context
    ▼
Selected Predictor Only
XGBoost | LightGBM | TCN | LSTM | Transformer
    │
    ▼
Expected Return + P(UP) + Uncertainty
    │
    ├──────── Risk State
    └──────── Current Portfolio
                 │
                 ▼
          Portfolio Policy / RL
                 │
                 ▼
            Target Weights
                 │
                 ▼
             Risk Shield
                 │
                 ▼
        Orders / Backtest / Trading
```

Router là **hard pre-router**, không phải dense ensemble. Trong production, mỗi
asset chỉ chạy qua một predictor. Toàn bộ expert chỉ được chạy offline để tạo
out-of-fold performance data phục vụ việc huấn luyện và audit router.

## Trạng thái hiện tại

Data foundation và model-ready feature pipeline đã hoạt động:

- 26 ETF đại diện equity, sector, rates, credit, commodities, real estate, USD
  và cash proxy.
- 7 chuỗi market/macro: VIX, Fed Funds, 2Y/10Y Treasury, yield curve, Baa credit
  spread và trade-weighted USD.
- 149,901 observation sau minimum-history filter.
- 124 numeric features và 12 targets.
- Khoảng dữ liệu xử lý: 1994-01-26 đến 2026-08-18.
- Parquet dùng schema chung cho tree models và sequence models.

Router Roadmap Phase 1 đã hoàn tất:

- immutable expert contracts và typed YAML configuration;
- lazy expert registry;
- eligibility filter;
- cost-aware rule-based hard selection;
- route-before-load prediction orchestration;
- causal feature access và prediction audit trail.

Router Phase 2 cold-start context cũng đã được triển khai:

- point-in-time metadata cho 26 asset;
- causal short-history feature estimates;
- cross-sectional embedding và hierarchical peer selection;
- feature-specific empirical-Bayes shrinkage;
- posterior uncertainty, missing mask và OOD score;
- pseudo-IPO simulator và full-universe audit.

Chi tiết nằm tại `docs/phase1-router.md` và `docs/phase2-cold-start.md`. Cả năm
expert trong cấu hình vẫn bị disable cho đến khi có model artifact đã train và
validate.

Dataset raw, source URL, checksum và coverage được mô tả tại
`data/phase1_manifest.json`. Processed schema và timing contract nằm trong
`data/processed/feature_manifest.json`.

## Data processing

Entry point:

```powershell
python -m core.preprocess --config config/pipeline.yaml --with-eda
```

Pipeline thực hiện:

1. Validate schema, price positivity và duplicate key của raw OHLCV.
2. Điều chỉnh OHLC bằng adjustment factor khi tính gap/overnight feature.
3. Tạo causal per-asset, rolling, trend và liquidity features.
4. Tạo market-context và cross-sectional features.
5. As-of join macro theo ngày thông tin có thể sử dụng.
6. Tạo executable labels từ open ngày `t+1` đến close ngày `t+h`.
7. Ghi compressed Parquet và manifest có SHA-256.

Raw data không bị forward-fill hay overwrite. Missing value được giữ nguyên để
tránh fit imputer trên toàn lịch sử. XGBoost/LightGBM có thể dùng NaN trực tiếp;
deep model dùng train-only standardizer và missing mask.

## Feature groups

- Returns/momentum: 1, 2, 5, 10, 20 và 60 phiên.
- Volatility: close-to-close, downside và Parkinson estimators.
- Distribution: rolling skew, kurtosis và historical VaR.
- Trend: EMA distance, normalized ATR, RSI, slope và rolling trend R².
- Dependence: return autocorrelation, beta/correlation với SPY.
- Liquidity: volume/dollar-volume z-score và Amihud proxy.
- Cross-section: percentile ranks, breadth và return dispersion.
- Market context: SPY return/momentum/volatility/drawdown.
- Macro: level, change, rolling z-score và observation-age features.
- Calendar: cyclic day-of-week và month encoding.

Không thực hiện global winsorization, scaling, imputation hoặc feature selection
trong bước này. Những transformation có tham số phải được fit bên trong từng
training fold.

## Target contract

Decision time mặc định là sau close ngày `t`; order được giả định fill ở adjusted
open ngày `t+1`.

```text
target_return_h
    = log(adjusted_close[t+h] / adjusted_open[t+1])

target_close_to_close_return_h
    = log(adjusted_close[t+h] / adjusted_close[t])

target_up_h
    = 1 nếu target_return_h > cost_buffer

target_trade_class_h
    = -1 / 0 / 1 theo cost-aware neutral zone
```

Các horizon hiện tại là 1, 5 và 20 phiên; cost buffer mặc định 10 bps.

## Model adapters

`core/datasets.py` cung cấp:

- `build_tabular_dataset`: numeric matrix, target và date/symbol metadata cho
  XGBoost/LightGBM.
- `TrainOnlyStandardizer`: scaler NaN-aware, bắt buộc fit trên train window.
- `PanelSequenceDataset`: causal sliding windows và missing masks cho
  TCN/LSTM/Transformer.

Smoke test thực tế trên chronological split 2015–2022/2023 đã train và predict
thành công với 124 features cho cả XGBoost regression và LightGBM classification.
Kết quả này chỉ xác nhận tương thích kỹ thuật, không được xem là performance claim.

## EDA

Chạy riêng:

```powershell
python -m core.eda --config config/pipeline.yaml
```

Report chính: `reports/eda/report.html`.

Artifacts gồm:

- data quality và coverage theo symbol;
- annualized return/volatility, skew, kurtosis, VaR/CVaR và drawdown;
- ADF stationarity tests;
- Ljung–Box tests cho return và squared return;
- recent return-correlation matrix;
- feature missingness và target balance;
- coverage, normalized-price, distribution, correlation và label plots.

EDA hiện tại cho thấy log-price phần lớn không stationary, return stationary và
squared returns có serial dependence mạnh ở nhiều asset — phù hợp với việc dùng
return targets và volatility/risk features. Missingness lớn nhất khoảng 16.2%,
chủ yếu do USD index chỉ có từ 2006; đây là structural missingness và được giữ lại.

## Leakage controls

- Feature tại `t` chỉ dùng market observation đến close `t`.
- Macro được join theo configured publication lag bằng backward as-of join.
- Primary label bắt đầu ở executable price `t+1`.
- OOF/walk-forward prediction là bắt buộc cho router training.
- Scaler/imputer/feature selector chỉ fit trên training fold.
- Time-series split cần purge overlapping labels và embargo tối thiểu bằng horizon.
- Final test period không được dùng để tune model, threshold hoặc risk limits.

## Project structure

```text
QuantAI/
├── config/
│   ├── pipeline.yaml
│   ├── router.yaml
│   ├── cold_start.yaml
│   └── universe.yaml
├── core/
│   ├── config.py
│   ├── datasets.py
│   ├── eda.py
│   ├── features.py
│   ├── preprocess.py
│   ├── experts/
│   └── router/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── scripts/download_phase1.py
│   ├── catalog.csv
│   └── phase1_manifest.json
├── reports/eda/
├── docs/
│   ├── phase1-router.md
│   └── phase2-cold-start.md
├── tests/
├── requirements.txt
└── ABOUT.md
```

## Setup

Python 3.12 được sử dụng trong lần validation hiện tại.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m core.preprocess --config config/pipeline.yaml --with-eda
```

## Phase 3 checkpoint

Phase 3 infrastructure is implemented and awaiting acceptance. It adds purged and
embargoed walk-forward splits, deterministic whole-asset/group holdout, a versioned OOF
prediction/loss schema, reliability-aware router model inputs, and cost-aware top-1
learned-routing contracts. The original checkpoint did not fit a router. Later
research-only router training is documented separately and failed its promotion gate.
See `docs/phase3-validation-router.md` and `docs/router-training-results.md`.

## Phase 4 checkpoint

Phase 4 portfolio/risk/RL infrastructure is implemented. Policy,
Risk Engine, and Risk Shield have independent typed interfaces. Cold-start covariance uses
factor-prior shrinkage and PSD projection; new assets remain on a conservative inverse-vol
policy and transition smoothly toward a future RL policy. Raw actions are projected by a
hard shield, while reward penalizes both the unsafe proposal and shield intervention.
The Gymnasium environment is operational, but no RL policy was trained. See
`docs/phase4-portfolio-risk-rl.md`.

## Frontend checkpoint

The React/TypeScript frontend is implemented and accepted. It includes a
cinematic Canvas particle landing, responsive dashboard shell, Portfolio Overview,
Router Inspector, Expert Performance, Risk Monitor and RL Diagnostics. Current data is
typed and explicitly simulated. Read-only backend system status is integrated,
while performance fixtures remain labeled and there is no live-broker connection.
Production build and component tests pass. See `docs/frontend-cinematic-dashboard.md`.

## Training and cost-aware checkpoint

The full XGBoost/LightGBM tree OOF stage is complete: 660/660 jobs succeeded and
330 checksum-valid partitions contain 216,216 held-asset predictions. The final
holdout remains physically sealed and training authorization is relocked. The
subsequent h5/h20 cost-aware checkpoint reduced modeled costs but failed the
cross-fold excess-alpha gate, so no learned router, deep expert or RL policy was
promoted.

## Roadmap

1. **Router Phase 1 — complete:** contracts, registry, eligibility, rule-based
   hard routing và route-before-load orchestration.
2. **Router Phase 2 — complete:** point-in-time metadata,
   peer prior, shrinkage, OOD và pseudo-IPO simulator.
3. **Router Phase 3 — complete:** walk-forward/asset holdout, OOF expert loss store và learned
   cost-aware router.
4. **Phase 4 — implemented:** deterministic portfolio baseline,
   Risk Engine, Risk Shield, risk-aware reward và untrained Gymnasium environment.
5. **Frontend — complete, accepted:** cinematic landing, animated data
   network và năm màn hình research dashboard.
6. **Tree training — complete:** 660 deterministic tree OOF jobs, stability
   analysis and router-headroom benchmarks are available.
7. **Cost-aware alpha — complete, gate failed:** h5/h20 holding-period execution
   is implemented; production router and RL remain locked pending stable excess alpha.
8. **Production serving infrastructure — complete, unpromoted:** safe native runtime,
   API/frontend E2E contract, exact serving lock, Dockerfile and CI are present;
   activation is blocked by the failed financial gates.
