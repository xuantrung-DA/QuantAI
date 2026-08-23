"""Conservative baseline and smooth handoff to an untrained future RL policy."""

from __future__ import annotations

import math

import numpy as np

from core.phase4_config import PolicySettings
from core.portfolio.types import PolicyInput, PortfolioPolicy, ProposedAllocation


class ConservativeAllocationPolicy:
    """Long-only inverse-volatility baseline with bounded forecast tilt."""

    def __init__(self, settings: PolicySettings, policy_id: str = "conservative_inverse_vol") -> None:
        self.settings = settings
        self._policy_id = policy_id

    @property
    def policy_id(self) -> str:
        return self._policy_id

    def propose(self, context: PolicyInput) -> ProposedAllocation:
        volatility = np.maximum(np.asarray(context.risk.annualized_volatility), 1e-6)
        base = 1.0 / volatility
        signal_scores: list[float] = []
        for forecast in context.forecasts:
            scale = max(forecast.uncertainty, 1e-4)
            standardized = np.clip(forecast.expected_return / scale, -2.0, 2.0)
            direction_confidence = max(
                0.0,
                (forecast.probability_up - self.settings.probability_floor)
                / max(1.0 - self.settings.probability_floor, 1e-6),
            )
            reliability = math.exp(-self.settings.ood_takeover_scale * forecast.ood_score)
            signal_scores.append(float(standardized * direction_confidence * reliability))
        tilt = np.exp(self.settings.forecast_tilt * np.asarray(signal_scores))
        raw = base * tilt
        normalized = raw / raw.sum() if raw.sum() > 0 else np.full(len(raw), 1.0 / len(raw))
        target = normalized * context.risk.risk_budget_multiplier
        return ProposedAllocation(
            as_of=context.portfolio.as_of,
            symbols=context.portfolio.symbols,
            target_weights=tuple(float(value) for value in target),
            policy_id=self.policy_id,
            diagnostics=(
                ("risk_budget_multiplier", context.risk.risk_budget_multiplier),
                ("forecast_tilt_l1", float(np.abs(tilt - 1.0).sum())),
            ),
        )


class UntrainedRLPolicy:
    @property
    def policy_id(self) -> str:
        return "rl_untrained"

    def propose(self, context: PolicyInput) -> ProposedAllocation:
        del context
        raise RuntimeError("RL policy artifact is unavailable; training is deferred")


class StaticAllocationPolicy:
    """Test-only stand-in for a future RL policy."""

    def __init__(self, weights: tuple[float, ...], policy_id: str = "static_test_policy") -> None:
        self.weights = weights
        self._policy_id = policy_id

    @property
    def policy_id(self) -> str:
        return self._policy_id

    def propose(self, context: PolicyInput) -> ProposedAllocation:
        return ProposedAllocation(
            context.portfolio.as_of, context.portfolio.symbols, self.weights, self.policy_id
        )


class SmoothTakeoverPolicy:
    """Blend conservative and candidate policies per asset as evidence accumulates."""

    def __init__(
        self,
        conservative: PortfolioPolicy,
        candidate: PortfolioPolicy,
        settings: PolicySettings,
    ) -> None:
        self.conservative = conservative
        self.candidate = candidate
        self.settings = settings

    @property
    def policy_id(self) -> str:
        return f"smooth_takeover:{self.conservative.policy_id}->{self.candidate.policy_id}"

    @staticmethod
    def _smoothstep(value: float) -> float:
        clipped = min(max(value, 0.0), 1.0)
        return clipped * clipped * (3.0 - 2.0 * clipped)

    def takeover_weights(self, context: PolicyInput) -> np.ndarray:
        width = self.settings.full_takeover_days - self.settings.cold_start_days
        values = []
        for forecast in context.forecasts:
            age_fraction = (forecast.history_days - self.settings.cold_start_days) / width
            age_weight = self._smoothstep(age_fraction)
            ood_weight = math.exp(-self.settings.ood_takeover_scale * forecast.ood_score)
            values.append(age_weight * ood_weight)
        return np.asarray(values, dtype=float)

    def propose(self, context: PolicyInput) -> ProposedAllocation:
        safe = self.conservative.propose(context)
        candidate = self.candidate.propose(context)
        if safe.symbols != candidate.symbols:
            raise ValueError("Policy candidates use different symbols")
        alpha = self.takeover_weights(context)
        safe_weights = np.asarray(safe.target_weights)
        candidate_weights = np.asarray(candidate.target_weights)
        target = (1.0 - alpha) * safe_weights + alpha * candidate_weights
        return ProposedAllocation(
            context.portfolio.as_of,
            context.portfolio.symbols,
            tuple(float(value) for value in target),
            self.policy_id,
            diagnostics=(
                ("mean_takeover_weight", float(alpha.mean())),
                ("minimum_takeover_weight", float(alpha.min())),
                ("maximum_takeover_weight", float(alpha.max())),
            ),
        )
