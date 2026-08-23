"""Protocols for predicting conditional expert loss from OOF data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from core.experts.specs import ExpertSpec
from core.router.router_context import RouterModelInput


@dataclass(frozen=True)
class PredictedExpertPerformance:
    model_id: str
    expected_loss: float
    uncertainty: float
    support: int

    def __post_init__(self) -> None:
        if self.expected_loss < 0 or self.uncertainty < 0 or self.support < 0:
            raise ValueError("Performance loss, uncertainty, and support must be non-negative")


@runtime_checkable
class ExpertPerformancePredictor(Protocol):
    @property
    def is_fitted(self) -> bool: ...

    def predict(
        self,
        context: RouterModelInput,
        eligible_specs: tuple[ExpertSpec, ...],
    ) -> tuple[PredictedExpertPerformance, ...]: ...


class UnfittedPerformancePredictor:
    """Production-safe placeholder until Phase-3 router training is authorized."""

    @property
    def is_fitted(self) -> bool:
        return False

    def predict(
        self,
        context: RouterModelInput,
        eligible_specs: tuple[ExpertSpec, ...],
    ) -> tuple[PredictedExpertPerformance, ...]:
        raise RuntimeError(
            "Learned router has no fitted performance artifact; model training is deferred"
        )


class StaticPerformancePredictor:
    """Deterministic test double; never use as a performance claim."""

    def __init__(self, values: dict[str, tuple[float, float, int]]) -> None:
        self.values = dict(values)

    @property
    def is_fitted(self) -> bool:
        return True

    def predict(
        self,
        context: RouterModelInput,
        eligible_specs: tuple[ExpertSpec, ...],
    ) -> tuple[PredictedExpertPerformance, ...]:
        del context
        missing = [spec.model_id for spec in eligible_specs if spec.model_id not in self.values]
        if missing:
            raise KeyError(f"Static predictor has no values for: {missing}")
        return tuple(
            PredictedExpertPerformance(spec.model_id, *self.values[spec.model_id])
            for spec in eligible_specs
        )
