"""Top-1 learned selection over predicted expert losses; no expert is run here."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import pandas as pd

from core.experts.specs import ExpertSpec
from core.router.learned_config import LearnedRouterSettings
from core.router.performance import PredictedExpertPerformance
from core.router.router_context import RouterModelInput


@dataclass(frozen=True)
class LearnedExpertScore:
    model_id: str
    selection_score: float
    expected_loss_component: float
    uncertainty_component: float
    latency_component: float
    compute_component: float
    switching_component: float
    support: int


@dataclass(frozen=True)
class LearnedRoutingDecision:
    symbol: str
    as_of: pd.Timestamp
    horizon: int
    selected_expert: str | None
    eligible_experts: tuple[str, ...]
    scores: tuple[LearnedExpertScore, ...]
    confidence: float
    used_fallback: bool
    reason: str
    ood_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of.isoformat(),
            "horizon": self.horizon,
            "selected_expert": self.selected_expert,
            "eligible_experts": list(self.eligible_experts),
            "scores": [score.__dict__ for score in self.scores],
            "confidence": self.confidence,
            "used_fallback": self.used_fallback,
            "reason": self.reason,
            "ood_score": self.ood_score,
        }


class CostAwareLearnedSelectionPolicy:
    def __init__(self, settings: LearnedRouterSettings) -> None:
        self.settings = settings

    @staticmethod
    def _fallback(specs: tuple[ExpertSpec, ...], preferred: str) -> ExpertSpec:
        explicit = next((spec for spec in specs if spec.model_id == preferred), None)
        return explicit or min(specs, key=lambda spec: (spec.fallback_priority, spec.model_id))

    def select(
        self,
        context: RouterModelInput,
        specs: tuple[ExpertSpec, ...],
        predictions: tuple[PredictedExpertPerformance, ...],
        previous_expert: str | None = None,
    ) -> LearnedRoutingDecision:
        if not specs:
            return LearnedRoutingDecision(
                symbol=context.symbol, as_of=context.as_of, horizon=context.horizon,
                selected_expert=None, eligible_experts=(), scores=(), confidence=0.0,
                used_fallback=True, reason="no_eligible_expert", ood_score=context.ood_score,
            )
        if context.ood_score >= self.settings.ood_threshold:
            fallback = self._fallback(specs, self.settings.fallback_model)
            return LearnedRoutingDecision(
                symbol=context.symbol, as_of=context.as_of, horizon=context.horizon,
                selected_expert=fallback.model_id,
                eligible_experts=tuple(spec.model_id for spec in specs), scores=(),
                confidence=0.0, used_fallback=True, reason="ood_fallback",
                ood_score=context.ood_score,
            )

        by_id = {value.model_id: value for value in predictions}
        expected = {spec.model_id for spec in specs}
        if set(by_id) != expected:
            raise ValueError("Performance predictions must match eligible experts exactly")

        scores: list[LearnedExpertScore] = []
        for spec in specs:
            estimate = by_id[spec.model_id]
            uncertainty = self.settings.uncertainty_weight * estimate.uncertainty
            latency = self.settings.latency_weight * spec.latency_ms
            compute = self.settings.compute_weight * spec.compute_cost
            switching = self.settings.switch_penalty if previous_expert and spec.model_id != previous_expert else 0.0
            scores.append(
                LearnedExpertScore(
                    model_id=spec.model_id,
                    selection_score=estimate.expected_loss + uncertainty + latency + compute + switching,
                    expected_loss_component=estimate.expected_loss,
                    uncertainty_component=uncertainty,
                    latency_component=latency,
                    compute_component=compute,
                    switching_component=switching,
                    support=estimate.support,
                )
            )
        scores.sort(key=lambda value: (value.selection_score, value.model_id))
        selected = scores[0]
        reason = "learned_cost_aware_top1"
        if previous_expert and previous_expert in {score.model_id for score in scores} and selected.model_id != previous_expert:
            prior = next(score for score in scores if score.model_id == previous_expert)
            improvement = prior.selection_score - selected.selection_score
            if improvement < self.settings.switch_minimum_improvement:
                selected = prior
                reason = "hysteresis_kept_previous"
        alternatives = [score for score in scores if score.model_id != selected.model_id]
        margin = min((score.selection_score for score in alternatives), default=selected.selection_score + 1.0) - selected.selection_score
        confidence = 1.0 - math.exp(-max(0.0, margin))
        return LearnedRoutingDecision(
            symbol=context.symbol, as_of=context.as_of, horizon=context.horizon,
            selected_expert=selected.model_id,
            eligible_experts=tuple(score.model_id for score in scores), scores=tuple(scores),
            confidence=float(confidence), used_fallback=False, reason=reason,
            ood_score=context.ood_score,
        )
