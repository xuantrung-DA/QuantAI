"""Immutable types shared by routing components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.experts.base import ExpertPrediction


@dataclass(frozen=True)
class PredictionQuery:
    symbol: str
    as_of: pd.Timestamp
    horizon: int
    max_latency_ms: float | None = None
    max_compute_cost: float | None = None

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("PredictionQuery.symbol must not be empty")
        if self.horizon < 1:
            raise ValueError("PredictionQuery.horizon must be positive")
        if self.max_latency_ms is not None and self.max_latency_ms < 0.0:
            raise ValueError("max_latency_ms must be non-negative")
        if self.max_compute_cost is not None and self.max_compute_cost < 0.0:
            raise ValueError("max_compute_cost must be non-negative")


@dataclass(frozen=True)
class DataAvailability:
    symbol: str
    as_of: pd.Timestamp
    history_days: int
    available_features: frozenset[str]
    data_quality: float
    first_observation: pd.Timestamp | None
    last_observation: pd.Timestamp | None

    def __post_init__(self) -> None:
        if self.history_days < 0:
            raise ValueError("history_days must be non-negative")
        if not 0.0 <= self.data_quality <= 1.0:
            raise ValueError("data_quality must be between zero and one")
        if self.last_observation is not None and self.last_observation > self.as_of:
            raise ValueError("DataAvailability contains a future observation")


@dataclass(frozen=True)
class RoutingRequest:
    query: PredictionQuery
    availability: DataAvailability

    def __post_init__(self) -> None:
        if self.query.symbol != self.availability.symbol:
            raise ValueError("Query and availability symbols differ")
        if self.query.as_of != self.availability.as_of:
            raise ValueError("Query and availability as_of values differ")


@dataclass(frozen=True)
class EligibilityResult:
    model_id: str
    eligible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ExpertScore:
    model_id: str
    selection_score: float
    priority_component: float
    latency_component: float
    compute_component: float


@dataclass(frozen=True)
class RoutingDecision:
    symbol: str
    as_of: pd.Timestamp
    horizon: int
    selected_expert: str | None
    eligible_experts: tuple[str, ...]
    scores: tuple[ExpertScore, ...]
    confidence: float
    used_fallback: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of.isoformat(),
            "horizon": self.horizon,
            "selected_expert": self.selected_expert,
            "eligible_experts": list(self.eligible_experts),
            "scores": [
                {
                    "model_id": score.model_id,
                    "selection_score": score.selection_score,
                    "priority_component": score.priority_component,
                    "latency_component": score.latency_component,
                    "compute_component": score.compute_component,
                }
                for score in self.scores
            ],
            "confidence": self.confidence,
            "used_fallback": self.used_fallback,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PredictionOutcome:
    query: PredictionQuery
    availability: DataAvailability
    decision: RoutingDecision
    prediction: ExpertPrediction | None

    def to_dict(self) -> dict[str, Any]:
        prediction = None
        if self.prediction is not None:
            prediction = {
                "symbol": self.prediction.symbol,
                "as_of": self.prediction.as_of.isoformat(),
                "horizon": self.prediction.horizon,
                "expected_return": self.prediction.expected_return,
                "probability_up": self.prediction.probability_up,
                "predicted_std": self.prediction.predicted_std,
                "model_id": self.prediction.model_id,
                "model_version": self.prediction.model_version,
                "trained_until": self.prediction.trained_until.isoformat(),
            }
        return {
            "query": {
                "symbol": self.query.symbol,
                "as_of": self.query.as_of.isoformat(),
                "horizon": self.query.horizon,
                "max_latency_ms": self.query.max_latency_ms,
                "max_compute_cost": self.query.max_compute_cost,
            },
            "availability": {
                "history_days": self.availability.history_days,
                "data_quality": self.availability.data_quality,
                "first_observation": (
                    self.availability.first_observation.isoformat()
                    if self.availability.first_observation is not None
                    else None
                ),
                "last_observation": (
                    self.availability.last_observation.isoformat()
                    if self.availability.last_observation is not None
                    else None
                ),
            },
            "decision": self.decision.to_dict(),
            "prediction": prediction,
        }
