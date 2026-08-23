"""Immutable expert metadata used by routing before a model is loaded."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class ExpertSpec:
    model_id: str
    family: str
    version: str
    minimum_history: int
    input_lookback: int
    required_features: tuple[str, ...]
    supported_horizons: tuple[int, ...]
    latency_ms: float
    compute_cost: float
    fallback_priority: int
    minimum_data_quality: float = 0.0
    enabled: bool = True
    trained_until: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("ExpertSpec.model_id must not be empty")
        if not self.family.strip() or not self.version.strip():
            raise ValueError("ExpertSpec family/version must not be empty")
        if self.minimum_history < 1 or self.input_lookback < 1:
            raise ValueError("minimum_history and input_lookback must be positive")
        if self.input_lookback > self.minimum_history:
            raise ValueError("input_lookback must not exceed minimum_history")
        if not self.supported_horizons or any(value < 1 for value in self.supported_horizons):
            raise ValueError("supported_horizons must contain positive integers")
        if self.latency_ms < 0.0 or self.compute_cost < 0.0:
            raise ValueError("latency_ms and compute_cost must be non-negative")
        if not 0.0 <= self.minimum_data_quality <= 1.0:
            raise ValueError("minimum_data_quality must be between zero and one")
        if len(set(self.required_features)) != len(self.required_features):
            raise ValueError("required_features contains duplicates")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "family": self.family,
            "version": self.version,
            "minimum_history": self.minimum_history,
            "input_lookback": self.input_lookback,
            "required_features": list(self.required_features),
            "supported_horizons": list(self.supported_horizons),
            "latency_ms": self.latency_ms,
            "compute_cost": self.compute_cost,
            "fallback_priority": self.fallback_priority,
            "minimum_data_quality": self.minimum_data_quality,
            "enabled": self.enabled,
            "trained_until": self.trained_until.isoformat() if self.trained_until is not None else None,
        }


def _parse_spec(raw: dict[str, Any]) -> ExpertSpec:
    trained_until = raw.get("trained_until")
    return ExpertSpec(
        model_id=str(raw["model_id"]),
        family=str(raw["family"]),
        version=str(raw["version"]),
        minimum_history=int(raw["minimum_history"]),
        input_lookback=int(raw["input_lookback"]),
        required_features=tuple(str(value) for value in raw.get("required_features", [])),
        supported_horizons=tuple(int(value) for value in raw["supported_horizons"]),
        latency_ms=float(raw["latency_ms"]),
        compute_cost=float(raw["compute_cost"]),
        fallback_priority=int(raw["fallback_priority"]),
        minimum_data_quality=float(raw.get("minimum_data_quality", 0.0)),
        enabled=bool(raw.get("enabled", True)),
        trained_until=pd.Timestamp(trained_until) if trained_until else None,
    )


def load_expert_specs(path: str | Path) -> tuple[ExpertSpec, ...]:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    records = payload.get("experts")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a non-empty 'experts' list in {config_path}")
    specs = tuple(_parse_spec(record) for record in records)
    model_ids = [spec.model_id for spec in specs]
    if len(model_ids) != len(set(model_ids)):
        raise ValueError("Duplicate model_id values found in expert configuration")
    return specs
