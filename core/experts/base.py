"""Common request/response contract for heterogeneous predictors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd

from core.experts.specs import ExpertSpec


@dataclass(frozen=True)
class ExpertInput:
    symbol: str
    as_of: pd.Timestamp
    horizon: int
    history: pd.DataFrame

    def __post_init__(self) -> None:
        if self.history.empty:
            raise ValueError("ExpertInput.history must not be empty")
        if "date" not in self.history.columns:
            raise ValueError("ExpertInput.history must contain a date column")
        dates = pd.to_datetime(self.history["date"])
        if dates.max() > self.as_of:
            raise ValueError("ExpertInput contains observations after as_of")
        if not dates.is_monotonic_increasing:
            raise ValueError("ExpertInput.history must be sorted chronologically")


@dataclass(frozen=True)
class ExpertPrediction:
    symbol: str
    as_of: pd.Timestamp
    horizon: int
    expected_return: float
    probability_up: float
    predicted_std: float
    model_id: str
    model_version: str
    trained_until: pd.Timestamp

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability_up <= 1.0:
            raise ValueError("probability_up must be between zero and one")
        if self.predicted_std < 0.0:
            raise ValueError("predicted_std must be non-negative")
        if self.trained_until > self.as_of:
            raise ValueError("Prediction model was trained beyond prediction as_of")


@runtime_checkable
class PredictionExpert(Protocol):
    @property
    def spec(self) -> ExpertSpec: ...

    def predict(self, request: ExpertInput) -> ExpertPrediction: ...
