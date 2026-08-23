export type DataMode = "SIMULATED" | "BACKTEST" | "LIVE";

export interface Forecast {
  symbol: string;
  expectedReturn: number;
  probabilityUp: number;
  uncertainty: number;
  historyDays: number;
  oodScore: number;
}

export interface PortfolioSnapshot {
  asOf: string;
  nav: number;
  dailyPnl: number;
  cashWeight: number;
  riskBudget: number;
  portfolioVolatility: number;
  drawdown: number;
}

export interface Holding {
  symbol: string;
  name: string;
  weight: number;
  targetWeight: number;
  pnl: number;
  volatility: number;
  status: "MATURE" | "PRIOR-BACKED" | "LOW-N";
}

export interface RouterCandidate {
  modelId: string;
  eligible: boolean;
  expectedLoss: number;
  uncertainty: number;
  latencyMs: number;
  computeCost: number;
  switchCost: number;
  score: number;
  selected: boolean;
}

export interface RouterFeature {
  name: string;
  mean: number;
  std: number;
  effectiveN: number;
  ownWeight: number;
  missing: boolean;
}

export interface ExpertMetric {
  model: string;
  regime: "TREND" | "RANGE" | "STRESS";
  huberLoss: number;
  brierLoss: number;
  latencyMs: number;
  computeCost: number;
}

export interface ShieldEvent {
  time: string;
  symbol: string;
  constraint: string;
  proposed: number;
  executed: number;
  status: "PROJECTED" | "PASSED" | "EMERGENCY";
}

export interface RLRewardComponent {
  label: string;
  value: number;
  kind: "gain" | "cost";
}
