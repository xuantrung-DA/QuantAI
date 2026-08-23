"""Contracts shared by deterministic and RL portfolio policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from core.risk.types import RiskState


@dataclass(frozen=True)
class Forecast:
    symbol: str
    expected_return: float
    probability_up: float
    uncertainty: float
    history_days: int
    ood_score: float

    def __post_init__(self) -> None:
        values = (self.expected_return, self.probability_up, self.uncertainty, self.ood_score)
        if not np.isfinite(values).all() or not 0 <= self.probability_up <= 1:
            raise ValueError("Invalid forecast values")
        if self.uncertainty < 0 or self.history_days < 0 or self.ood_score < 0:
            raise ValueError("Forecast uncertainty/history/OOD must be non-negative")


@dataclass(frozen=True)
class PortfolioState:
    as_of: pd.Timestamp
    symbols: tuple[str, ...]
    current_weights: tuple[float, ...]
    cash_weight: float
    nav: float
    peak_nav: float

    def __post_init__(self) -> None:
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("Portfolio symbols must be non-empty and unique")
        if len(self.current_weights) != len(self.symbols):
            raise ValueError("Portfolio weights differ from symbols")
        if self.nav <= 0 or self.peak_nav <= 0:
            raise ValueError("Portfolio NAV must be positive")
        if not np.isfinite((*self.current_weights, self.cash_weight)).all():
            raise ValueError("Portfolio weights must be finite")


@dataclass(frozen=True)
class PolicyInput:
    portfolio: PortfolioState
    forecasts: tuple[Forecast, ...]
    risk: RiskState

    def __post_init__(self) -> None:
        symbols = self.portfolio.symbols
        if tuple(value.symbol for value in self.forecasts) != symbols:
            raise ValueError("Forecast order must match portfolio symbols")
        if self.risk.symbols != symbols or self.risk.as_of != self.portfolio.as_of:
            raise ValueError("Risk and portfolio identities differ")


@dataclass(frozen=True)
class ProposedAllocation:
    as_of: pd.Timestamp
    symbols: tuple[str, ...]
    target_weights: tuple[float, ...]
    policy_id: str
    diagnostics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if len(self.symbols) != len(self.target_weights):
            raise ValueError("Proposed weights differ from symbols")
        if not self.policy_id or not np.isfinite(self.target_weights).all():
            raise ValueError("Invalid proposed allocation")


@runtime_checkable
class PortfolioPolicy(Protocol):
    @property
    def policy_id(self) -> str: ...

    def propose(self, context: PolicyInput) -> ProposedAllocation: ...
