"""Unified hard router orchestration without expert inference."""

from __future__ import annotations

from core.experts.registry import ExpertRegistry
from core.router.eligibility import EligibilityFilter
from core.router.selection import RuleBasedSelectionPolicy
from core.router.types import RoutingDecision, RoutingRequest


class UnifiedRouter:
    def __init__(
        self,
        registry: ExpertRegistry,
        eligibility_filter: EligibilityFilter,
        selection_policy: RuleBasedSelectionPolicy,
    ) -> None:
        self.registry = registry
        self.eligibility_filter = eligibility_filter
        self.selection_policy = selection_policy

    def route(self, request: RoutingRequest) -> RoutingDecision:
        specs = self.registry.specs()
        eligibility = self.eligibility_filter.filter(specs, request)
        return self.selection_policy.select(specs, eligibility, request)
