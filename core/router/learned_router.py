"""Learned pre-router composition with explicit eligibility and unfitted state."""

from __future__ import annotations

from core.experts.registry import ExpertRegistry
from core.router.eligibility import EligibilityFilter
from core.router.learned_selection import CostAwareLearnedSelectionPolicy, LearnedRoutingDecision
from core.router.performance import ExpertPerformancePredictor
from core.router.router_context import RouterModelInput
from core.router.types import RoutingRequest


class LearnedHardRouter:
    def __init__(
        self,
        registry: ExpertRegistry,
        eligibility_filter: EligibilityFilter,
        performance_predictor: ExpertPerformancePredictor,
        selection_policy: CostAwareLearnedSelectionPolicy,
    ) -> None:
        self.registry = registry
        self.eligibility_filter = eligibility_filter
        self.performance_predictor = performance_predictor
        self.selection_policy = selection_policy

    def route(
        self,
        request: RoutingRequest,
        context: RouterModelInput,
        previous_expert: str | None = None,
    ) -> LearnedRoutingDecision:
        if context.symbol != request.query.symbol or context.as_of != request.query.as_of:
            raise ValueError("Routing request and learned context identity differ")
        if context.horizon != request.query.horizon:
            raise ValueError("Routing request and learned context horizons differ")
        specs = self.registry.specs()
        eligibility = self.eligibility_filter.filter(specs, request)
        allowed = {result.model_id for result in eligibility if result.eligible}
        eligible_specs = tuple(spec for spec in specs if spec.model_id in allowed)
        if not eligible_specs:
            return self.selection_policy.select(context, (), ())
        if context.ood_score >= self.selection_policy.settings.ood_threshold:
            # OOD fallback uses cheap spec metadata and does not invoke a learned artifact.
            return self.selection_policy.select(context, eligible_specs, ())
        predictions = self.performance_predictor.predict(context, eligible_specs)
        return self.selection_policy.select(
            context, eligible_specs, predictions, previous_expert=previous_expert
        )
