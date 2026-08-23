"""Configuration for learned, cost-aware hard routing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class LearnedRouterSettings:
    enabled: bool
    training_deferred: bool
    uncertainty_weight: float
    latency_weight: float
    compute_weight: float
    switch_penalty: float
    switch_minimum_improvement: float
    ood_threshold: float
    fallback_model: str

    def __post_init__(self) -> None:
        weights = (
            self.uncertainty_weight,
            self.latency_weight,
            self.compute_weight,
            self.switch_penalty,
            self.switch_minimum_improvement,
            self.ood_threshold,
        )
        if any(value < 0 for value in weights):
            raise ValueError("Learned-router penalties and thresholds must be non-negative")
        if not self.fallback_model:
            raise ValueError("fallback_model must not be empty")


def load_learned_router_config(
    path: str | Path = "config/learned_router.yaml",
) -> LearnedRouterSettings:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return LearnedRouterSettings(
        enabled=bool(raw.get("enabled", False)),
        training_deferred=bool(raw.get("training_deferred", True)),
        uncertainty_weight=float(raw["uncertainty_weight"]),
        latency_weight=float(raw["latency_weight"]),
        compute_weight=float(raw["compute_weight"]),
        switch_penalty=float(raw.get("switch_penalty", 0.0)),
        switch_minimum_improvement=float(raw.get("switch_minimum_improvement", 0.0)),
        ood_threshold=float(raw["ood_threshold"]),
        fallback_model=str(raw["fallback_model"]),
    )
