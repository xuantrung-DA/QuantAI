"""Phase-4 integration audit with synthetic returns; no policy training occurs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.phase4_config import load_phase4_config
from core.portfolio.policies import ConservativeAllocationPolicy, SmoothTakeoverPolicy, StaticAllocationPolicy
from core.portfolio.types import Forecast, PolicyInput, PortfolioState, ProposedAllocation
from core.risk.engine import FactorShrinkageRiskEngine
from core.risk.shield import ConvexRiskShield
from core.risk.types import RiskRequest
from core.rl.environment import MarketStep, QuantPortfolioEnv
from core.rl.reward import RiskAwareReward


def run_audit(report_dir: Path = Path("reports/risk")) -> dict[str, object]:
    cfg = load_phase4_config()
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=120)
    market = pd.Series(rng.normal(0.0, 0.009, len(dates)), index=dates, name="MARKET")
    returns = pd.DataFrame(
        {
            "A": market.to_numpy() + rng.normal(0, 0.006, len(dates)),
            "B": 0.7 * market.to_numpy() + rng.normal(0, 0.005, len(dates)),
            "C": -0.2 * market.to_numpy() + rng.normal(0, 0.004, len(dates)),
            "NEW": np.r_[np.full(110, np.nan), market.to_numpy()[-10:] + rng.normal(0, 0.008, 10)],
        }, index=dates,
    )
    request = RiskRequest(
        as_of=dates[-1], symbols=("A", "B", "C", "NEW"), returns=returns,
        benchmark_returns=market, current_weights=(0.15, 0.15, 0.10, 0.02),
        peak_nav=1.0, current_nav=0.92, beta_priors=(1.0, 0.8, 0.0, 1.1),
        annual_volatility_priors=(0.20, 0.16, 0.12, 0.24),
        liquidity_trade_limits=(0.20, 0.20, 0.15, 0.03),
    )
    risk = FactorShrinkageRiskEngine(cfg.risk).estimate(request)
    portfolio = PortfolioState(
        request.as_of, request.symbols, request.current_weights,
        1.0 - sum(request.current_weights), request.current_nav, request.peak_nav,
    )
    forecasts = tuple(
        Forecast(symbol, expected, probability, uncertainty, age, ood)
        for symbol, expected, probability, uncertainty, age, ood in zip(
            request.symbols, (0.01, 0.008, 0.004, 0.02), (0.60, 0.58, 0.52, 0.65),
            (0.08, 0.08, 0.06, 0.20), (300, 300, 300, 10), (0.1, 0.1, 0.2, 0.8),
            strict=True,
        )
    )
    context = PolicyInput(portfolio, forecasts, risk)
    conservative = ConservativeAllocationPolicy(cfg.policy)
    candidate = StaticAllocationPolicy((0.05, 0.05, 0.05, 0.85), "mock_rl_only")
    takeover = SmoothTakeoverPolicy(conservative, candidate, cfg.policy)
    takeover_weights = takeover.takeover_weights(context)
    safe_proposal = takeover.propose(context)
    shield = ConvexRiskShield(cfg.shield)
    safe_result = shield.project(safe_proposal, portfolio, risk)
    unsafe_result = shield.project(
        ProposedAllocation(request.as_of, request.symbols, (1.0, 1.0, 1.0, 1.0), "unsafe_probe"),
        portfolio, risk,
    )
    reward_model = RiskAwareReward(cfg.reward, cfg.risk.annualization)
    realized = (0.005, -0.002, 0.001, 0.01)
    safe_reward = reward_model.calculate(portfolio, risk, safe_result, realized, risk.drawdown)
    unsafe_reward = reward_model.calculate(portfolio, risk, unsafe_result, realized, risk.drawdown)
    next_request = type(request)(**{**request.__dict__, "as_of": request.as_of + pd.Timedelta(days=1)})
    env = QuantPortfolioEnv(
        (MarketStep(forecasts, request, realized), MarketStep(forecasts, next_request, realized)),
        portfolio, FactorShrinkageRiskEngine(cfg.risk), shield, reward_model,
    )
    observation, _ = env.reset(seed=42)
    _, env_reward, terminated, truncated, info = env.step(np.ones(4, dtype=np.float32))

    eigenvalues = np.linalg.eigvalsh(risk.covariance_matrix())
    hard_names = {"long_only", "minimum_weight", "maximum_weight", "gross_leverage", "net_exposure", "minimum_cash", "portfolio_volatility"}
    hard_post_violations = [
        value.name for value in unsafe_result.post_violations if value.name in hard_names
    ]
    passed = (
        eigenvalues.min() >= -1e-8
        and risk.effective_observations[-1] == 10
        and takeover_weights[-1] == 0.0
        and not hard_post_violations
        and unsafe_reward.shield_penalty > safe_reward.shield_penalty
        and not terminated and not truncated
        and np.isfinite(env_reward)
        and env.observation_space.contains(observation)
        and cfg.training_deferred
    )
    summary: dict[str, object] = {
        "status": "PASS" if passed else "FAIL",
        "training_performed": False,
        "training_deferred": cfg.training_deferred,
        "risk_estimator": risk.estimator,
        "minimum_covariance_eigenvalue": float(eigenvalues.min()),
        "effective_observations": dict(zip(risk.symbols, risk.effective_observations, strict=True)),
        "risk_budget_multiplier": risk.risk_budget_multiplier,
        "cold_start_takeover_weight": float(takeover_weights[-1]),
        "shield_status": unsafe_result.status,
        "shield_pre_violations": [value.name for value in unsafe_result.pre_violations],
        "shield_hard_post_violations": hard_post_violations,
        "unsafe_shield_penalty": unsafe_reward.shield_penalty,
        "safe_shield_penalty": safe_reward.shield_penalty,
        "environment_step_reward_finite": bool(np.isfinite(env_reward)),
        "environment_intervention_l1": info["shield"].intervention_l1,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(risk.covariance_matrix(), index=risk.symbols, columns=risk.symbols).to_csv(
        report_dir / "phase4_covariance_audit.csv"
    )
    (report_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    summary = run_audit()
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
