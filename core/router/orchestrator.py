"""Route first, then load and run only the selected prediction expert."""

from __future__ import annotations

from core.experts.base import ExpertInput, ExpertPrediction
from core.experts.registry import ExpertRegistry
from core.router.audit import AuditSink, NullAuditSink
from core.router.feature_provider import FeatureProvider
from core.router.router import UnifiedRouter
from core.router.types import PredictionOutcome, PredictionQuery, RoutingRequest


class PredictionContractError(RuntimeError):
    pass


class PredictionOrchestrator:
    def __init__(
        self,
        registry: ExpertRegistry,
        router: UnifiedRouter,
        feature_provider: FeatureProvider,
        audit_sink: AuditSink | None = None,
    ) -> None:
        self.registry = registry
        self.router = router
        self.feature_provider = feature_provider
        self.audit_sink = audit_sink or NullAuditSink()

    @staticmethod
    def _validate_prediction(
        prediction: ExpertPrediction,
        query: PredictionQuery,
        model_id: str,
        model_version: str,
    ) -> None:
        mismatches: list[str] = []
        if prediction.symbol != query.symbol:
            mismatches.append("symbol")
        if prediction.as_of != query.as_of:
            mismatches.append("as_of")
        if prediction.horizon != query.horizon:
            mismatches.append("horizon")
        if prediction.model_id != model_id:
            mismatches.append("model_id")
        if prediction.model_version != model_version:
            mismatches.append("model_version")
        if mismatches:
            raise PredictionContractError(
                "Expert prediction violates contract fields: " + ",".join(mismatches)
            )

    def predict(self, query: PredictionQuery) -> PredictionOutcome:
        availability = self.feature_provider.describe(query)
        request = RoutingRequest(query=query, availability=availability)
        decision = self.router.route(request)

        if decision.selected_expert is None:
            outcome = PredictionOutcome(
                query=query,
                availability=availability,
                decision=decision,
                prediction=None,
            )
            self.audit_sink.record(outcome)
            return outcome

        spec = self.registry.get_spec(decision.selected_expert)
        feature_view = self.feature_provider.get_view(
            query=query,
            required_features=spec.required_features,
            lookback=spec.input_lookback,
        )
        # The factory is called only after routing and causal feature validation.
        expert = self.registry.load(decision.selected_expert)
        prediction = expert.predict(
            ExpertInput(
                symbol=query.symbol,
                as_of=query.as_of,
                horizon=query.horizon,
                history=feature_view,
            )
        )
        self._validate_prediction(
            prediction,
            query=query,
            model_id=spec.model_id,
            model_version=spec.version,
        )
        if spec.trained_until is not None and prediction.trained_until != spec.trained_until:
            raise PredictionContractError("Prediction trained_until differs from registered spec")

        outcome = PredictionOutcome(
            query=query,
            availability=availability,
            decision=decision,
            prediction=prediction,
        )
        self.audit_sink.record(outcome)
        return outcome
