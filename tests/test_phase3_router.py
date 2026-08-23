from __future__ import annotations

import pandas as pd
import pytest

from core.experts.registry import ExpertRegistry
from core.experts.specs import ExpertSpec
from core.router.eligibility import EligibilityFilter
from core.router.learned_config import LearnedRouterSettings
from core.router.learned_router import LearnedHardRouter
from core.router.learned_selection import CostAwareLearnedSelectionPolicy
from core.router.performance import StaticPerformancePredictor, UnfittedPerformancePredictor
from core.router.router_context import RouterContextEncoder, RouterModelInput
from core.router.types import DataAvailability, PredictionQuery, RoutingRequest
from core.router.cold_start_types import FeaturePosterior


def spec(model_id: str, cost: float, priority: int) -> ExpertSpec:
    return ExpertSpec(
        model_id=model_id, family=model_id, version="mock", minimum_history=5,
        input_lookback=5, required_features=("ret_1",), supported_horizons=(5,),
        latency_ms=2.0, compute_cost=cost, fallback_priority=priority,
        enabled=True, trained_until=pd.Timestamp("2023-12-31"),
    )


def settings(**overrides: object) -> LearnedRouterSettings:
    values = {
        "enabled": False, "training_deferred": True, "uncertainty_weight": 0.2,
        "latency_weight": 0.0, "compute_weight": 0.1, "switch_penalty": 0.0,
        "switch_minimum_improvement": 0.02, "ood_threshold": 0.9,
        "fallback_model": "lgbm",
    }
    values.update(overrides)
    return LearnedRouterSettings(**values)  # type: ignore[arg-type]


def context(ood: float = 0.1) -> RouterModelInput:
    return RouterModelInput(
        symbol="NEW", as_of=pd.Timestamp("2024-02-01"), horizon=5,
        feature_names=("vol__mean", "vol__std", "ood_score"),
        feature_values=(0.2, 0.05, ood), categorical_context=(("sector", "tech"),),
        ood_score=ood,
    )


def request() -> RoutingRequest:
    query = PredictionQuery("NEW", pd.Timestamp("2024-02-01"), 5)
    return RoutingRequest(
        query=query,
        availability=DataAvailability(
            symbol="NEW", as_of=query.as_of, history_days=20,
            available_features=frozenset({"ret_1"}), data_quality=1.0,
            first_observation=pd.Timestamp("2024-01-01"), last_observation=query.as_of,
        ),
    )


def registry() -> ExpertRegistry:
    result = ExpertRegistry()
    # Factories deliberately fail: learned routing must never load an expert.
    result.register(spec("xgb", 1.0, 1), lambda: (_ for _ in ()).throw(AssertionError("loaded xgb")))
    result.register(spec("lgbm", 0.5, 0), lambda: (_ for _ in ()).throw(AssertionError("loaded lgbm")))
    return result


def test_router_context_contains_reliability_but_not_ticker_identity() -> None:
    posterior = FeaturePosterior(
        symbol="NEW", as_of=pd.Timestamp("2024-02-01"), feature_names=("vol",),
        means=(0.2,), stds=(0.1,), effective_n=(10,), own_weights=(0.4,),
        missing_mask=(False,), peer_group_id="sector:tech", peer_symbols=("A",),
        ood_score=0.2, history_days=10,
    )
    encoded = RouterContextEncoder.encode_posterior(posterior, 5, (("sector", "tech"),))
    assert "vol__own_weight" in encoded.feature_names
    assert "vol__missing" in encoded.feature_names
    assert "symbol" not in encoded.feature_names
    assert all(name != "symbol" for name, _ in encoded.categorical_context)


def test_unfitted_predictor_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="training is deferred"):
        UnfittedPerformancePredictor().predict(context(), (spec("xgb", 1.0, 1),))


def test_learned_router_selects_one_without_loading_any_expert() -> None:
    models = registry()
    predictor = StaticPerformancePredictor({"xgb": (0.10, 0.02, 100), "lgbm": (0.14, 0.02, 100)})
    router = LearnedHardRouter(models, EligibilityFilter(), predictor, CostAwareLearnedSelectionPolicy(settings()))
    decision = router.route(request(), context())
    assert decision.selected_expert == "lgbm"  # lower total loss after compute cost
    assert models.loaded_model_ids() == ()
    assert len(decision.scores) == 2


def test_ood_uses_fallback_without_calling_performance_model() -> None:
    models = registry()
    router = LearnedHardRouter(models, EligibilityFilter(), UnfittedPerformancePredictor(), CostAwareLearnedSelectionPolicy(settings()))
    decision = router.route(request(), context(ood=1.2))
    assert decision.selected_expert == "lgbm"
    assert decision.reason == "ood_fallback"


def test_hysteresis_keeps_previous_when_gain_is_too_small() -> None:
    models = registry()
    predictor = StaticPerformancePredictor({"xgb": (0.145, 0.0, 100), "lgbm": (0.149, 0.0, 100)})
    policy = CostAwareLearnedSelectionPolicy(settings(compute_weight=0.0, switch_minimum_improvement=0.01))
    router = LearnedHardRouter(models, EligibilityFilter(), predictor, policy)
    decision = router.route(request(), context(), previous_expert="lgbm")
    assert decision.selected_expert == "lgbm"
    assert decision.reason == "hysteresis_kept_previous"
