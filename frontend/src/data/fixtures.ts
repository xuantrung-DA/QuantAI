import type {
  ExpertMetric,
  Forecast,
  Holding,
  PortfolioSnapshot,
  RLRewardComponent,
  RouterCandidate,
  RouterFeature,
  ShieldEvent,
} from "../contracts";

export const dataMode = "SIMULATED" as const;

export const snapshot: PortfolioSnapshot = {
  asOf: "2026-08-18T20:00:00Z",
  nav: 1_284_620,
  dailyPnl: 8_412,
  cashWeight: 0.18,
  riskBudget: 0.72,
  portfolioVolatility: 0.108,
  drawdown: 0.034,
};

export const holdings: Holding[] = [
  { symbol: "SPY", name: "US Equity", weight: 0.18, targetWeight: 0.17, pnl: 0.0082, volatility: 0.142, status: "MATURE" },
  { symbol: "TLT", name: "Long Treasury", weight: 0.15, targetWeight: 0.14, pnl: -0.0021, volatility: 0.169, status: "MATURE" },
  { symbol: "GLD", name: "Gold", weight: 0.14, targetWeight: 0.16, pnl: 0.0054, volatility: 0.151, status: "MATURE" },
  { symbol: "XLK", name: "Technology", weight: 0.13, targetWeight: 0.12, pnl: 0.0118, volatility: 0.207, status: "MATURE" },
  { symbol: "HYG", name: "High Yield", weight: 0.12, targetWeight: 0.11, pnl: 0.0014, volatility: 0.091, status: "MATURE" },
  { symbol: "NEW", name: "Pseudo IPO", weight: 0.04, targetWeight: 0.02, pnl: -0.0042, volatility: 0.241, status: "PRIOR-BACKED" },
];

export const navSeries = [100, 101.4, 100.8, 103.1, 104.7, 103.9, 106.2, 108.8, 107.9, 111.2, 113.1, 112.4, 116.3, 118.7, 117.5, 121.4, 124.1, 123.2, 126.8, 128.4];
export const volatilitySeries = [12, 14, 13, 17, 15, 19, 16, 18, 14, 16, 20, 17, 15, 19, 21, 18, 22, 20, 23, 21];

export const forecasts: Forecast[] = [
  { symbol: "SPY", expectedReturn: 0.0068, probabilityUp: 0.64, uncertainty: 0.082, historyDays: 8194, oodScore: 0.08 },
  { symbol: "TLT", expectedReturn: 0.0031, probabilityUp: 0.57, uncertainty: 0.104, historyDays: 6002, oodScore: 0.11 },
  { symbol: "GLD", expectedReturn: 0.0054, probabilityUp: 0.61, uncertainty: 0.091, historyDays: 5001, oodScore: 0.09 },
  { symbol: "XLK", expectedReturn: 0.0089, probabilityUp: 0.68, uncertainty: 0.118, historyDays: 6200, oodScore: 0.13 },
  { symbol: "NEW", expectedReturn: 0.0112, probabilityUp: 0.59, uncertainty: 0.224, historyDays: 10, oodScore: 0.81 },
];

export const routerCandidates: RouterCandidate[] = [
  { modelId: "XGBOOST", eligible: true, expectedLoss: 0.094, uncertainty: 0.016, latencyMs: 3.2, computeCost: 0.7, switchCost: 0, score: 0.105, selected: false },
  { modelId: "LIGHTGBM", eligible: true, expectedLoss: 0.088, uncertainty: 0.014, latencyMs: 2.5, computeCost: 0.5, switchCost: 0, score: 0.097, selected: true },
  { modelId: "TCN", eligible: false, expectedLoss: 0.081, uncertainty: 0.029, latencyMs: 11.8, computeCost: 2.4, switchCost: 0.002, score: 0.131, selected: false },
  { modelId: "LSTM", eligible: false, expectedLoss: 0.086, uncertainty: 0.034, latencyMs: 15.4, computeCost: 3.1, switchCost: 0.002, score: 0.151, selected: false },
  { modelId: "TRANSFORMER", eligible: false, expectedLoss: 0.079, uncertainty: 0.041, latencyMs: 28.7, computeCost: 5.8, switchCost: 0.002, score: 0.174, selected: false },
];

export const routerFeatures: RouterFeature[] = [
  { name: "VOLATILITY_20", mean: 0.241, std: 0.052, effectiveN: 10, ownWeight: 0.14, missing: false },
  { name: "TREND_SLOPE_20", mean: 0.008, std: 0.019, effectiveN: 10, ownWeight: 0.14, missing: false },
  { name: "LIQUIDITY_LOG_DV", mean: 15.82, std: 1.34, effectiveN: 10, ownWeight: 0.18, missing: false },
  { name: "BETA_SPY_60", mean: 1.12, std: 0.27, effectiveN: 0, ownWeight: 0, missing: true },
  { name: "AUTOCORR_1_60", mean: -0.03, std: 0.18, effectiveN: 0, ownWeight: 0, missing: true },
];

const modelBase = [
  ["XGBOOST", 0.092, 0.188, 3.2, 0.7],
  ["LIGHTGBM", 0.087, 0.181, 2.5, 0.5],
  ["TCN", 0.083, 0.176, 11.8, 2.4],
  ["LSTM", 0.089, 0.184, 15.4, 3.1],
  ["TRANSFORMER", 0.081, 0.172, 28.7, 5.8],
] as const;

export const expertMetrics: ExpertMetric[] = modelBase.flatMap(([model, huber, brier, latencyMs, computeCost], modelIndex) =>
  (["TREND", "RANGE", "STRESS"] as const).map((regime, regimeIndex) => ({
    model,
    regime,
    huberLoss: huber + regimeIndex * 0.009 + modelIndex * 0.001,
    brierLoss: brier + regimeIndex * 0.012,
    latencyMs,
    computeCost,
  })),
);

export const covariance = [
  [1.00, 0.31, 0.12, 0.72, 0.08],
  [0.31, 1.00, -0.18, 0.21, 0.42],
  [0.12, -0.18, 1.00, 0.08, 0.03],
  [0.72, 0.21, 0.08, 1.00, 0.12],
  [0.08, 0.42, 0.03, 0.12, 1.00],
];

export const shieldEvents: ShieldEvent[] = [
  { time: "14:32:08", symbol: "NEW", constraint: "LIQUIDITY", proposed: 0.14, executed: 0.05, status: "PROJECTED" },
  { time: "14:31:52", symbol: "XLK", constraint: "MAX_POSITION", proposed: 0.24, executed: 0.20, status: "PROJECTED" },
  { time: "14:30:11", symbol: "SPY", constraint: "WITHIN_LIMITS", proposed: 0.17, executed: 0.17, status: "PASSED" },
  { time: "14:28:44", symbol: "PORT", constraint: "VOLATILITY", proposed: 0.18, executed: 0.15, status: "PROJECTED" },
];

export const rewardComponents: RLRewardComponent[] = [
  { label: "NET RETURN", value: 0.0084, kind: "gain" },
  { label: "VOLATILITY", value: -0.0012, kind: "cost" },
  { label: "DOWNSIDE", value: -0.0003, kind: "cost" },
  { label: "DRAWDOWN", value: -0.0008, kind: "cost" },
  { label: "TURNOVER", value: -0.0011, kind: "cost" },
  { label: "SHIELD", value: -0.0024, kind: "cost" },
];
