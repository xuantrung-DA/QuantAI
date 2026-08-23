from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core.phase4_config import load_phase4_config
from core.portfolio.policies import (
    ConservativeAllocationPolicy,
    SmoothTakeoverPolicy,
    StaticAllocationPolicy,
    UntrainedRLPolicy,
)
from core.portfolio.types import Forecast, PolicyInput, PortfolioState, ProposedAllocation
from core.risk.engine import FactorShrinkageRiskEngine
from core.risk.shield import ConvexRiskShield
from core.rl.environment import MarketStep, QuantPortfolioEnv
from core.rl.reward import RiskAwareReward


def make_request():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=100)
    market = pd.Series(rng.normal(0, 0.008, len(dates)), index=dates, name="SPY")
    returns = pd.DataFrame(
        {
            "OLD_A": 1.1 * market.to_numpy() + rng.normal(0, 0.005, len(dates)),
            "OLD_B": 0.7 * market.to_numpy() + rng.normal(0, 0.004, len(dates)),
            "NEW": np.r_[np.full(92, np.nan), market.to_numpy()[-8:] + rng.normal(0, 0.006, 8)],
        }, index=dates,
    )
    from core.risk.types import RiskRequest
    return RiskRequest(
        dates[-1], ("OLD_A", "OLD_B", "NEW"), returns, market,
        (0.20, 0.20, 0.05), 1.0, 1.0, (1.0, 0.8, 1.2),
        (0.20, 0.16, 0.24), (0.30, 0.30, 0.05),
    )


def make_context(history: tuple[int, int, int] = (200, 200, 10)) -> PolicyInput:
    cfg = load_phase4_config()
    risk = FactorShrinkageRiskEngine(cfg.risk).estimate(make_request())
    portfolio = PortfolioState(
        risk.as_of, risk.symbols, (0.20, 0.20, 0.05), 0.55, 1.0, 1.0
    )
    forecasts = tuple(
        Forecast(symbol, value, probability, uncertainty, age, ood)
        for symbol, value, probability, uncertainty, age, ood in zip(
            risk.symbols, (0.02, 0.01, 0.03), (0.60, 0.55, 0.70),
            (0.10, 0.08, 0.20), history, (0.1, 0.1, 0.8), strict=True,
        )
    )
    return PolicyInput(portfolio, forecasts, risk)


def hard_violation_names(result) -> set[str]:
    return {
        value.name for value in result.post_violations
        if value.name not in {"turnover", "liquidity"}
    }


def test_conservative_policy_uses_dynamic_risk_budget() -> None:
    cfg = load_phase4_config()
    context = make_context()
    proposal = ConservativeAllocationPolicy(cfg.policy).propose(context)
    assert sum(proposal.target_weights) == pytest.approx(context.risk.risk_budget_multiplier)
    assert all(value >= 0 for value in proposal.target_weights)


def test_smooth_takeover_keeps_new_asset_on_conservative_policy() -> None:
    cfg = load_phase4_config()
    context = make_context(history=(300, 300, 10))
    safe = ConservativeAllocationPolicy(cfg.policy)
    candidate = StaticAllocationPolicy((0.05, 0.05, 0.90))
    blended = SmoothTakeoverPolicy(safe, candidate, cfg.policy)
    alpha = blended.takeover_weights(context)
    result = blended.propose(context)
    safe_result = safe.propose(context)
    assert alpha[2] == 0.0
    assert result.target_weights[2] == pytest.approx(safe_result.target_weights[2])
    assert alpha[0] > 0.0


def test_untrained_rl_policy_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="training is deferred"):
        UntrainedRLPolicy().propose(make_context())


def test_shield_projects_unsafe_action_and_enforces_hard_limits() -> None:
    cfg = load_phase4_config()
    context = make_context()
    shield = ConvexRiskShield(cfg.shield)
    unsafe = ProposedAllocation(
        context.portfolio.as_of, context.portfolio.symbols, (0.8, 0.4, 0.3), "unsafe"
    )
    result = shield.project(unsafe, context.portfolio, context.risk)
    assert result.pre_violations
    assert result.intervention_l1 > 0
    assert not hard_violation_names(result)
    assert result.cash_weight >= cfg.shield.minimum_cash_weight - 1e-6


def test_reward_penalizes_relying_on_shield() -> None:
    cfg = load_phase4_config()
    context = make_context()
    shield = ConvexRiskShield(cfg.shield)
    reward = RiskAwareReward(cfg.reward, cfg.risk.annualization)
    safe_weights = ConservativeAllocationPolicy(cfg.policy).propose(context)
    safe = shield.project(safe_weights, context.portfolio, context.risk)
    unsafe = shield.project(
        ProposedAllocation(context.portfolio.as_of, context.portfolio.symbols, (1.0, 1.0, 1.0), "unsafe"),
        context.portfolio, context.risk,
    )
    realized = (0.0, 0.0, 0.0)
    safe_reward = reward.calculate(context.portfolio, context.risk, safe, realized, context.risk.drawdown)
    unsafe_reward = reward.calculate(context.portfolio, context.risk, unsafe, realized, context.risk.drawdown)
    assert unsafe_reward.shield_penalty > safe_reward.shield_penalty
    assert unsafe_reward.reward < safe_reward.reward


def test_gym_environment_executes_projected_action() -> None:
    cfg = load_phase4_config()
    context = make_context()
    first_request = make_request()
    next_request = replace(first_request, as_of=first_request.as_of + pd.Timedelta(days=1))
    steps = (
        MarketStep(context.forecasts, first_request, (0.01, -0.01, 0.02)),
        MarketStep(context.forecasts, next_request, (0.00, 0.01, -0.01)),
    )
    env = QuantPortfolioEnv(
        steps, context.portfolio, FactorShrinkageRiskEngine(cfg.risk), ConvexRiskShield(cfg.shield),
        RiskAwareReward(cfg.reward, cfg.risk.annualization),
    )
    observation, _ = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    observation, reward, terminated, truncated, info = env.step(
        np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
    )
    assert np.isfinite(reward)
    assert not terminated and not truncated
    assert info["shield"].intervention_l1 > 0
    assert env.observation_space.contains(observation)
