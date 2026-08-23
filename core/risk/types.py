"""Immutable contracts for Risk Engine and Risk Shield."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


def _validate_symbols(symbols: tuple[str, ...]) -> None:
    if not symbols or len(set(symbols)) != len(symbols) or any(not value for value in symbols):
        raise ValueError("symbols must be non-empty and unique")


@dataclass(frozen=True)
class RiskRequest:
    as_of: pd.Timestamp
    symbols: tuple[str, ...]
    returns: pd.DataFrame
    benchmark_returns: pd.Series
    current_weights: tuple[float, ...]
    peak_nav: float
    current_nav: float
    beta_priors: tuple[float, ...]
    annual_volatility_priors: tuple[float, ...]
    liquidity_trade_limits: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_symbols(self.symbols)
        size = len(self.symbols)
        vectors = (
            self.current_weights,
            self.beta_priors,
            self.annual_volatility_priors,
            self.liquidity_trade_limits,
        )
        if any(len(vector) != size for vector in vectors):
            raise ValueError("RiskRequest vector lengths must match symbols")
        if list(self.returns.columns) != list(self.symbols):
            raise ValueError("returns columns must exactly match symbols")
        if not isinstance(self.returns.index, pd.DatetimeIndex):
            raise ValueError("returns must use a DatetimeIndex")
        if len(self.returns) and self.returns.index.max() > self.as_of:
            raise ValueError("RiskRequest contains future asset returns")
        if len(self.benchmark_returns) and self.benchmark_returns.index.max() > self.as_of:
            raise ValueError("RiskRequest contains future benchmark returns")
        if self.peak_nav <= 0 or self.current_nav <= 0 or self.current_nav > self.peak_nav + 1e-9:
            raise ValueError("Invalid current/peak NAV")
        if any(value <= 0 for value in self.annual_volatility_priors):
            raise ValueError("Volatility priors must be positive")
        if any(value < 0 for value in self.liquidity_trade_limits):
            raise ValueError("Liquidity trade limits must be non-negative")


@dataclass(frozen=True)
class RiskState:
    as_of: pd.Timestamp
    symbols: tuple[str, ...]
    annualized_covariance: tuple[tuple[float, ...], ...]
    annualized_volatility: tuple[float, ...]
    effective_observations: tuple[int, ...]
    beta_estimates: tuple[float, ...]
    current_portfolio_volatility: float
    drawdown: float
    regime: str
    risk_budget_multiplier: float
    liquidity_trade_limits: tuple[float, ...]
    estimator: str
    diagnostics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        _validate_symbols(self.symbols)
        size = len(self.symbols)
        if len(self.annualized_covariance) != size or any(len(row) != size for row in self.annualized_covariance):
            raise ValueError("Risk covariance shape differs from symbols")
        vectors = (
            self.annualized_volatility,
            self.effective_observations,
            self.beta_estimates,
            self.liquidity_trade_limits,
        )
        if any(len(vector) != size for vector in vectors):
            raise ValueError("RiskState vector lengths differ from symbols")
        covariance = self.covariance_matrix()
        if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T, atol=1e-10):
            raise ValueError("Covariance must be finite and symmetric")
        if np.linalg.eigvalsh(covariance).min() < -1e-8:
            raise ValueError("Covariance must be positive semidefinite")
        if not 0 <= self.drawdown <= 1 or not 0 <= self.risk_budget_multiplier <= 1:
            raise ValueError("drawdown and risk_budget_multiplier must be in [0, 1]")

    def covariance_matrix(self) -> np.ndarray:
        return np.asarray(self.annualized_covariance, dtype=float)

    def volatility_map(self) -> dict[str, float]:
        return dict(zip(self.symbols, self.annualized_volatility, strict=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(), "symbols": list(self.symbols),
            "annualized_covariance": [list(row) for row in self.annualized_covariance],
            "annualized_volatility": list(self.annualized_volatility),
            "effective_observations": list(self.effective_observations),
            "beta_estimates": list(self.beta_estimates),
            "current_portfolio_volatility": self.current_portfolio_volatility,
            "drawdown": self.drawdown, "regime": self.regime,
            "risk_budget_multiplier": self.risk_budget_multiplier,
            "liquidity_trade_limits": list(self.liquidity_trade_limits),
            "estimator": self.estimator, "diagnostics": dict(self.diagnostics),
        }


@runtime_checkable
class RiskEngine(Protocol):
    def estimate(self, request: RiskRequest) -> RiskState: ...


@dataclass(frozen=True)
class ShieldConstraints:
    long_only: bool
    minimum_weight: float
    maximum_weight: float
    maximum_gross_leverage: float
    maximum_net_exposure: float
    minimum_cash_weight: float
    maximum_turnover: float
    maximum_portfolio_volatility: float
    solver: str = "CLARABEL"

    def __post_init__(self) -> None:
        if self.minimum_weight > self.maximum_weight:
            raise ValueError("minimum_weight must not exceed maximum_weight")
        if self.long_only and self.minimum_weight < 0:
            raise ValueError("long-only minimum_weight cannot be negative")
        positive = (
            self.maximum_weight, self.maximum_gross_leverage,
            self.maximum_net_exposure, self.maximum_turnover,
            self.maximum_portfolio_volatility,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Shield maximum constraints must be positive")
        if not 0 <= self.minimum_cash_weight <= 1:
            raise ValueError("minimum_cash_weight must be in [0, 1]")


@dataclass(frozen=True)
class ConstraintViolation:
    name: str
    amount: float


@dataclass(frozen=True)
class ShieldResult:
    as_of: pd.Timestamp
    symbols: tuple[str, ...]
    proposed_weights: tuple[float, ...]
    executed_weights: tuple[float, ...]
    cash_weight: float
    status: str
    pre_violations: tuple[ConstraintViolation, ...]
    post_violations: tuple[ConstraintViolation, ...]
    intervention_l1: float
    relaxed_constraints: tuple[str, ...]

    def __post_init__(self) -> None:
        size = len(self.symbols)
        if len(self.proposed_weights) != size or len(self.executed_weights) != size:
            raise ValueError("ShieldResult vector lengths differ from symbols")
        if self.intervention_l1 < 0 or not np.isfinite(self.intervention_l1):
            raise ValueError("Invalid shield intervention")
