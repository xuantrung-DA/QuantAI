"""Gymnasium environment wiring raw actions through Risk Shield before execution."""

from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.portfolio.types import Forecast, PortfolioState, ProposedAllocation
from core.risk.shield import ConvexRiskShield
from core.risk.types import RiskEngine, RiskRequest, RiskState
from core.rl.reward import RiskAwareReward


@dataclass(frozen=True)
class MarketStep:
    forecasts: tuple[Forecast, ...]
    risk_request: RiskRequest
    realized_returns: tuple[float, ...]

    def __post_init__(self) -> None:
        if tuple(value.symbol for value in self.forecasts) != self.risk_request.symbols:
            raise ValueError("MarketStep forecasts and risk symbols differ")
        if len(self.realized_returns) != len(self.risk_request.symbols):
            raise ValueError("MarketStep returns and risk symbols differ")
        if not np.isfinite(self.realized_returns).all():
            raise ValueError("MarketStep realized returns must be finite")


class QuantPortfolioEnv(gym.Env[np.ndarray, np.ndarray]):
    """Research-only environment. It contains no trained policy."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        steps: tuple[MarketStep, ...],
        initial_portfolio: PortfolioState,
        risk_engine: RiskEngine,
        shield: ConvexRiskShield,
        reward_model: RiskAwareReward,
    ) -> None:
        super().__init__()
        if not steps:
            raise ValueError("Environment requires at least one market step")
        symbols = initial_portfolio.symbols
        if any(step.risk_request.symbols != symbols for step in steps):
            raise ValueError("All environment steps must use the initial symbol universe")
        if steps[0].risk_request.as_of != initial_portfolio.as_of:
            raise ValueError("First risk state and initial portfolio dates differ")
        if any(steps[index].risk_request.as_of >= steps[index + 1].risk_request.as_of for index in range(len(steps) - 1)):
            raise ValueError("Environment risk states must be chronological")
        self.steps = steps
        self.initial_portfolio = initial_portfolio
        self.risk_engine = risk_engine
        self.shield = shield
        self.reward_model = reward_model
        self.action_space = spaces.Box(-1.0, 1.0, shape=(len(symbols),), dtype=np.float32)
        # Per asset: current weight, expected return, P(up), uncertainty, log-age,
        # OOD, volatility; plus cash, drawdown, risk budget and regime flag.
        observation_size = len(symbols) * 7 + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_size,), dtype=np.float32
        )
        self._index = 0
        self._portfolio = initial_portfolio
        self._risk = self._estimate_current_risk()

    def _estimate_current_risk(self) -> RiskState:
        template = self.steps[self._index].risk_request
        request = replace(
            template,
            current_weights=self._portfolio.current_weights,
            current_nav=self._portfolio.nav,
            peak_nav=self._portfolio.peak_nav,
        )
        return self.risk_engine.estimate(request)

    def _observation(self) -> np.ndarray:
        step = self.steps[self._index]
        values: list[float] = []
        for index, forecast in enumerate(step.forecasts):
            values.extend(
                (
                    self._portfolio.current_weights[index], forecast.expected_return,
                    forecast.probability_up, forecast.uncertainty,
                    float(np.log1p(forecast.history_days)), forecast.ood_score,
                    self._risk.annualized_volatility[index],
                )
            )
        values.extend(
            (
                self._portfolio.cash_weight, self._risk.drawdown,
                self._risk.risk_budget_multiplier,
                1.0 if self._risk.regime == "stressed" else 0.0,
            )
        )
        return np.asarray(values, dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        del options
        self._index = 0
        self._portfolio = self.initial_portfolio
        self._risk = self._estimate_current_risk()
        return self._observation(), {"as_of": self._portfolio.as_of.isoformat()}

    def step(self, action: np.ndarray):
        if not self.action_space.contains(np.asarray(action, dtype=np.float32)):
            raise ValueError("Action is outside the declared [-1, 1] weight space")
        market = self.steps[self._index]
        proposal = ProposedAllocation(
            self._portfolio.as_of, self._portfolio.symbols,
            tuple(float(value) for value in action), "rl_raw_action",
        )
        shield_result = self.shield.project(proposal, self._portfolio, self._risk)
        executed = np.asarray(shield_result.executed_weights)
        gross_return = float(executed @ np.asarray(market.realized_returns))
        turnover = float(np.abs(executed - np.asarray(self._portfolio.current_weights)).sum())
        transaction_cost = turnover * self.reward_model.settings.transaction_cost_bps / 10_000.0
        net_return = gross_return - transaction_cost
        next_nav = max(self._portfolio.nav * (1.0 + net_return), 1e-8)
        next_peak = max(self._portfolio.peak_nav, next_nav)
        next_drawdown = max(0.0, 1.0 - next_nav / next_peak)
        breakdown = self.reward_model.calculate(
            self._portfolio, self._risk, shield_result,
            market.realized_returns, next_drawdown,
        )
        self._index += 1
        terminated = self._index >= len(self.steps)
        next_date = market.risk_request.as_of if terminated else self.steps[self._index].risk_request.as_of
        self._portfolio = replace(
            self._portfolio,
            as_of=next_date,
            current_weights=shield_result.executed_weights,
            cash_weight=shield_result.cash_weight,
            nav=next_nav,
            peak_nav=next_peak,
        )
        if terminated:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            self._risk = self._estimate_current_risk()
            observation = self._observation()
        info = {
            "as_of": market.risk_request.as_of.isoformat(),
            "shield": shield_result,
            "reward_breakdown": breakdown,
            "nav": next_nav,
        }
        return observation, breakdown.reward, terminated, False, info
