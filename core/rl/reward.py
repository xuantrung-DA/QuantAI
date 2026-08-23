"""Risk-aware reward with explicit penalties for raw shield violations."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core.phase4_config import RewardSettings
from core.portfolio.types import PortfolioState
from core.risk.types import RiskState, ShieldResult


@dataclass(frozen=True)
class RewardBreakdown:
    reward: float
    gross_return: float
    transaction_cost: float
    net_return: float
    volatility_penalty: float
    downside_penalty: float
    drawdown_penalty: float
    turnover_penalty: float
    shield_penalty: float


class RiskAwareReward:
    """Reward executed PnL while penalizing unsafe proposals before projection.

    Penalizing both pre-shield violations and intervention distance prevents a policy
    from repeatedly proposing impossible leverage and relying on the shield for free.
    """

    def __init__(self, settings: RewardSettings, annualization: int = 252) -> None:
        self.settings = settings
        self.annualization = annualization

    def calculate(
        self,
        portfolio: PortfolioState,
        risk: RiskState,
        shield: ShieldResult,
        realized_returns: tuple[float, ...],
        next_drawdown: float,
    ) -> RewardBreakdown:
        if len(realized_returns) != len(portfolio.symbols):
            raise ValueError("Realized returns differ from portfolio symbols")
        executed = np.asarray(shield.executed_weights)
        current = np.asarray(portfolio.current_weights)
        gross_return = float(executed @ np.asarray(realized_returns, dtype=float))
        turnover = float(np.abs(executed - current).sum())
        transaction_cost = turnover * self.settings.transaction_cost_bps / 10_000.0
        net_return = gross_return - transaction_cost
        annual_vol = math.sqrt(max(float(executed @ risk.covariance_matrix() @ executed), 0.0))
        daily_variance = (annual_vol / math.sqrt(self.annualization)) ** 2
        volatility_penalty = self.settings.volatility_penalty * daily_variance
        downside_penalty = self.settings.downside_penalty * max(-net_return, 0.0) ** 2
        drawdown_increase = max(0.0, next_drawdown - risk.drawdown)
        drawdown_penalty = self.settings.drawdown_penalty * drawdown_increase
        turnover_penalty = self.settings.turnover_penalty * turnover
        raw_violation = sum(value.amount for value in shield.pre_violations)
        shield_penalty = self.settings.shield_intervention_penalty * (
            shield.intervention_l1 + raw_violation
        )
        reward = (
            net_return - volatility_penalty - downside_penalty - drawdown_penalty
            - turnover_penalty - shield_penalty
        )
        return RewardBreakdown(
            reward=float(reward), gross_return=gross_return,
            transaction_cost=float(transaction_cost), net_return=float(net_return),
            volatility_penalty=float(volatility_penalty),
            downside_penalty=float(downside_penalty),
            drawdown_penalty=float(drawdown_penalty),
            turnover_penalty=float(turnover_penalty), shield_penalty=float(shield_penalty),
        )
