"""Phase-1 deterministic hard-selection policy."""

from __future__ import annotations

import math

from core.experts.specs import ExpertSpec
from core.router.types import EligibilityResult, ExpertScore, RoutingDecision, RoutingRequest


class RuleBasedSelectionPolicy:
    def __init__(
        self,
        preferred_models: tuple[str, ...] = (),
        latency_weight: float = 0.001,
        compute_weight: float = 0.01,
    ) -> None:
        if latency_weight < 0.0 or compute_weight < 0.0:
            raise ValueError("Selection weights must be non-negative")
        self.preferred_models = preferred_models
        self.latency_weight = latency_weight
        self.compute_weight = compute_weight

    def _priority(self, spec: ExpertSpec) -> float:
        try:
            return float(self.preferred_models.index(spec.model_id))
        except ValueError:
            return float(len(self.preferred_models) + spec.fallback_priority)

    def select(
        self,
        specs: tuple[ExpertSpec, ...],
        eligibility: tuple[EligibilityResult, ...],
        request: RoutingRequest,
    ) -> RoutingDecision:
        eligibility_by_id = {result.model_id: result for result in eligibility}
        eligible_specs = [
            spec for spec in specs if eligibility_by_id[spec.model_id].eligible
        ]
        if not eligible_specs:
            rejected = "; ".join(
                f"{result.model_id}={','.join(result.reasons)}" for result in eligibility
            )
            return RoutingDecision(
                symbol=request.query.symbol,
                as_of=request.query.as_of,
                horizon=request.query.horizon,
                selected_expert=None,
                eligible_experts=(),
                scores=(),
                confidence=0.0,
                used_fallback=True,
                reason=f"no_eligible_expert: {rejected}",
            )

        scores: list[ExpertScore] = []
        for spec in eligible_specs:
            priority = self._priority(spec)
            latency = self.latency_weight * spec.latency_ms
            compute = self.compute_weight * spec.compute_cost
            scores.append(
                ExpertScore(
                    model_id=spec.model_id,
                    selection_score=priority + latency + compute,
                    priority_component=priority,
                    latency_component=latency,
                    compute_component=compute,
                )
            )
        scores.sort(key=lambda value: (value.selection_score, value.model_id))
        selected = scores[0]
        if len(scores) == 1:
            confidence = 1.0
        else:
            margin = max(0.0, scores[1].selection_score - selected.selection_score)
            confidence = 1.0 - math.exp(-margin)

        preferred = bool(self.preferred_models) and selected.model_id == self.preferred_models[0]
        return RoutingDecision(
            symbol=request.query.symbol,
            as_of=request.query.as_of,
            horizon=request.query.horizon,
            selected_expert=selected.model_id,
            eligible_experts=tuple(score.model_id for score in scores),
            scores=tuple(scores),
            confidence=float(confidence),
            used_fallback=bool(self.preferred_models) and not preferred,
            reason="rule_based_cost_aware_selection",
        )
