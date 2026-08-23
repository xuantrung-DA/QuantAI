"""Deterministic expert eligibility rules evaluated before selection."""

from __future__ import annotations

from core.experts.specs import ExpertSpec
from core.router.types import EligibilityResult, RoutingRequest


class EligibilityFilter:
    def evaluate(self, spec: ExpertSpec, request: RoutingRequest) -> EligibilityResult:
        reasons: list[str] = []
        query = request.query
        availability = request.availability

        if not spec.enabled:
            reasons.append("expert_disabled")
        if query.horizon not in spec.supported_horizons:
            reasons.append("unsupported_horizon")
        if availability.history_days < spec.minimum_history:
            reasons.append("insufficient_history")
        missing_features = sorted(
            set(spec.required_features).difference(availability.available_features)
        )
        if missing_features:
            reasons.append("missing_features:" + ",".join(missing_features))
        if availability.data_quality < spec.minimum_data_quality:
            reasons.append("insufficient_data_quality")
        if query.max_latency_ms is not None and spec.latency_ms > query.max_latency_ms:
            reasons.append("latency_budget_exceeded")
        if query.max_compute_cost is not None and spec.compute_cost > query.max_compute_cost:
            reasons.append("compute_budget_exceeded")
        if spec.trained_until is not None and spec.trained_until > query.as_of:
            reasons.append("model_trained_after_as_of")

        return EligibilityResult(
            model_id=spec.model_id,
            eligible=not reasons,
            reasons=tuple(reasons),
        )

    def filter(
        self, specs: tuple[ExpertSpec, ...], request: RoutingRequest
    ) -> tuple[EligibilityResult, ...]:
        return tuple(self.evaluate(spec, request) for spec in specs)
