"""Typed Phase-4 portfolio/risk/RL infrastructure configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.config import resolve_path
from core.risk.types import ShieldConstraints


@dataclass(frozen=True)
class RiskEngineSettings:
    annualization: int
    minimum_observations: int
    shrinkage_strength: float
    variance_floor: float
    target_portfolio_volatility: float
    stress_market_volatility: float
    drawdown_soft_limit: float
    drawdown_hard_limit: float
    stressed_regime_multiplier: float


@dataclass(frozen=True)
class PolicySettings:
    forecast_tilt: float
    probability_floor: float
    cold_start_days: int
    full_takeover_days: int
    ood_takeover_scale: float


@dataclass(frozen=True)
class RewardSettings:
    volatility_penalty: float
    downside_penalty: float
    drawdown_penalty: float
    turnover_penalty: float
    shield_intervention_penalty: float
    transaction_cost_bps: float


@dataclass(frozen=True)
class Phase4Settings:
    training_deferred: bool
    risk: RiskEngineSettings
    shield: ShieldConstraints
    policy: PolicySettings
    reward: RewardSettings


def load_phase4_config(path: str | Path = "config/phase4.yaml") -> Phase4Settings:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    risk = raw["risk_engine"]
    shield = raw["risk_shield"]
    policy = raw["policy"]
    reward = raw["reward"]
    result = Phase4Settings(
        training_deferred=bool(raw.get("training_deferred", True)),
        risk=RiskEngineSettings(**risk),
        shield=ShieldConstraints(**shield),
        policy=PolicySettings(**policy),
        reward=RewardSettings(**reward),
    )
    if result.risk.annualization < 1 or result.risk.minimum_observations < 2:
        raise ValueError("Invalid risk-engine sample settings")
    if result.risk.shrinkage_strength <= 0 or result.risk.variance_floor <= 0:
        raise ValueError("Risk shrinkage parameters must be positive")
    if result.policy.full_takeover_days <= result.policy.cold_start_days:
        raise ValueError("full_takeover_days must exceed cold_start_days")
    if any(value < 0 for value in result.reward.__dict__.values()):
        raise ValueError("Reward penalties must be non-negative")
    return result
