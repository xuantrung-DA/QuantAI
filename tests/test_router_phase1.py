from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core.experts.base import ExpertInput, ExpertPrediction
from core.experts.registry import ExpertRegistry
from core.experts.specs import ExpertSpec
from core.router.audit import InMemoryAuditSink
from core.router.config import load_router_config
from core.router.eligibility import EligibilityFilter
from core.router.feature_provider import PanelFeatureProvider
from core.router.orchestrator import PredictionContractError, PredictionOrchestrator
from core.router.router import UnifiedRouter
from core.router.selection import RuleBasedSelectionPolicy
from core.router.types import DataAvailability, PredictionQuery, RoutingRequest


def make_spec(
    model_id: str,
    *,
    priority: int = 10,
    minimum_history: int = 5,
    input_lookback: int = 3,
    required_features: tuple[str, ...] = ("feature_a",),
    latency_ms: float = 2.0,
    compute_cost: float = 1.0,
    enabled: bool = True,
) -> ExpertSpec:
    return ExpertSpec(
        model_id=model_id,
        family="test",
        version="1.0",
        minimum_history=minimum_history,
        input_lookback=input_lookback,
        required_features=required_features,
        supported_horizons=(1, 5, 20),
        latency_ms=latency_ms,
        compute_cost=compute_cost,
        fallback_priority=priority,
        minimum_data_quality=0.5,
        enabled=enabled,
        trained_until=pd.Timestamp("2023-12-31"),
    )


class MockExpert:
    def __init__(
        self,
        spec: ExpertSpec,
        *,
        wrong_model_id: str | None = None,
    ) -> None:
        self._spec = spec
        self.wrong_model_id = wrong_model_id
        self.calls = 0
        self.last_input: ExpertInput | None = None

    @property
    def spec(self) -> ExpertSpec:
        return self._spec

    def predict(self, request: ExpertInput) -> ExpertPrediction:
        self.calls += 1
        self.last_input = request
        return ExpertPrediction(
            symbol=request.symbol,
            as_of=request.as_of,
            horizon=request.horizon,
            expected_return=0.01,
            probability_up=0.55,
            predicted_std=0.02,
            model_id=self.wrong_model_id or self.spec.model_id,
            model_version=self.spec.version,
            trained_until=pd.Timestamp("2023-12-31"),
        )


def feature_panel(rows: int = 20) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=rows)
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": "NEW",
            "feature_a": np.arange(rows, dtype=float),
            "feature_b": np.linspace(0.0, 1.0, rows),
        }
    )


def build_orchestrator(
    registry: ExpertRegistry,
    panel: pd.DataFrame,
    preferred: tuple[str, ...],
    audit: InMemoryAuditSink | None = None,
) -> PredictionOrchestrator:
    router = UnifiedRouter(
        registry=registry,
        eligibility_filter=EligibilityFilter(),
        selection_policy=RuleBasedSelectionPolicy(preferred_models=preferred),
    )
    return PredictionOrchestrator(
        registry=registry,
        router=router,
        feature_provider=PanelFeatureProvider(panel, quality_features=["feature_a", "feature_b"]),
        audit_sink=audit,
    )


def test_router_config_declares_all_five_experts_disabled_until_trained() -> None:
    settings, specs = load_router_config("config/router.yaml")
    assert {spec.model_id for spec in specs} == {
        "xgboost",
        "lightgbm",
        "tcn",
        "lstm",
        "transformer",
    }
    assert not any(spec.enabled for spec in specs)
    assert settings.preferred_models[:2] == ("lightgbm", "xgboost")


def test_eligibility_reports_every_rejection_reason() -> None:
    spec = make_spec(
        "deep",
        minimum_history=60,
        input_lookback=60,
        required_features=("feature_a", "missing_feature"),
        latency_ms=25.0,
        compute_cost=10.0,
    )
    query = PredictionQuery(
        symbol="NEW",
        as_of=pd.Timestamp("2024-01-31"),
        horizon=5,
        max_latency_ms=10.0,
        max_compute_cost=5.0,
    )
    availability = DataAvailability(
        symbol="NEW",
        as_of=query.as_of,
        history_days=20,
        available_features=frozenset({"feature_a"}),
        data_quality=0.4,
        first_observation=pd.Timestamp("2024-01-01"),
        last_observation=pd.Timestamp("2024-01-30"),
    )
    result = EligibilityFilter().evaluate(spec, RoutingRequest(query, availability))
    assert not result.eligible
    assert set(result.reasons) == {
        "insufficient_history",
        "missing_features:missing_feature",
        "insufficient_data_quality",
        "latency_budget_exceeded",
        "compute_budget_exceeded",
    }


def test_orchestrator_loads_and_runs_only_selected_expert() -> None:
    registry = ExpertRegistry()
    selected_spec = make_spec("selected", priority=1)
    other_spec = make_spec("other", priority=2)
    selected = MockExpert(selected_spec)
    other = MockExpert(other_spec)
    factory_calls = {"selected": 0, "other": 0}

    def selected_factory() -> MockExpert:
        factory_calls["selected"] += 1
        return selected

    def other_factory() -> MockExpert:
        factory_calls["other"] += 1
        return other

    registry.register(selected_spec, selected_factory)
    registry.register(other_spec, other_factory)
    audit = InMemoryAuditSink()
    orchestrator = build_orchestrator(registry, feature_panel(), ("selected", "other"), audit)
    query = PredictionQuery("NEW", pd.Timestamp("2024-01-26"), 5)

    outcome = orchestrator.predict(query)

    assert outcome.decision.selected_expert == "selected"
    assert factory_calls == {"selected": 1, "other": 0}
    assert registry.loaded_model_ids() == ("selected",)
    assert selected.calls == 1 and other.calls == 0
    assert selected.last_input is not None
    assert len(selected.last_input.history) == selected_spec.input_lookback
    assert selected.last_input.history["date"].max() <= query.as_of
    assert len(audit.records) == 1
    assert audit.records[0]["decision"]["selected_expert"] == "selected"


def test_panel_feature_provider_never_returns_future_rows() -> None:
    panel = feature_panel(20)
    provider = PanelFeatureProvider(panel, quality_features=["feature_a"])
    query = PredictionQuery("NEW", pd.Timestamp("2024-01-10"), 5)
    availability = provider.describe(query)
    view = provider.get_view(query, ["feature_a"], lookback=3)
    assert availability.history_days == 8
    assert availability.last_observation == pd.Timestamp("2024-01-10")
    assert view["date"].max() == pd.Timestamp("2024-01-10")
    assert view["date"].min() == pd.Timestamp("2024-01-08")


def test_unknown_ticker_returns_audited_no_prediction_without_loading_models() -> None:
    registry = ExpertRegistry()
    spec = make_spec("fallback")
    expert = MockExpert(spec)
    registry.register(spec, lambda: expert)
    audit = InMemoryAuditSink()
    orchestrator = build_orchestrator(registry, feature_panel(), ("fallback",), audit)

    outcome = orchestrator.predict(
        PredictionQuery("NEVER_SEEN", pd.Timestamp("2024-01-26"), 5)
    )

    assert outcome.prediction is None
    assert outcome.decision.selected_expert is None
    assert "insufficient_history" in outcome.decision.reason
    assert registry.loaded_model_ids() == ()
    assert len(audit.records) == 1


def test_budget_filter_forces_configured_fallback() -> None:
    registry = ExpertRegistry()
    preferred = make_spec("preferred", latency_ms=20.0, compute_cost=10.0)
    fallback = make_spec("fallback", latency_ms=2.0, compute_cost=1.0)
    preferred_expert = MockExpert(preferred)
    fallback_expert = MockExpert(fallback)
    registry.register_instance(preferred_expert)
    registry.register_instance(fallback_expert)
    orchestrator = build_orchestrator(registry, feature_panel(), ("preferred", "fallback"))

    outcome = orchestrator.predict(
        PredictionQuery(
            "NEW",
            pd.Timestamp("2024-01-26"),
            5,
            max_latency_ms=5.0,
            max_compute_cost=2.0,
        )
    )

    assert outcome.decision.selected_expert == "fallback"
    assert outcome.decision.used_fallback
    assert preferred_expert.calls == 0
    assert fallback_expert.calls == 1


def test_prediction_contract_mismatch_is_rejected() -> None:
    registry = ExpertRegistry()
    spec = make_spec("correct")
    registry.register_instance(MockExpert(spec, wrong_model_id="wrong"))
    orchestrator = build_orchestrator(registry, feature_panel(), ("correct",))
    with pytest.raises(PredictionContractError, match="model_id"):
        orchestrator.predict(PredictionQuery("NEW", pd.Timestamp("2024-01-26"), 5))


def test_registry_rejects_duplicate_ids_and_invalid_specs() -> None:
    registry = ExpertRegistry()
    spec = make_spec("duplicate")
    registry.register_instance(MockExpert(spec))
    with pytest.raises(KeyError, match="already registered"):
        registry.register_instance(MockExpert(spec))
    with pytest.raises(ValueError, match="input_lookback"):
        replace(spec, minimum_history=2, input_lookback=3)
