"""Typed Phase-1 router selection configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.config import resolve_path
from core.experts.specs import ExpertSpec, load_expert_specs


@dataclass(frozen=True)
class RouterSettings:
    preferred_models: tuple[str, ...]
    latency_weight: float
    compute_weight: float

    def __post_init__(self) -> None:
        if len(self.preferred_models) != len(set(self.preferred_models)):
            raise ValueError("preferred_models contains duplicates")
        if self.latency_weight < 0.0 or self.compute_weight < 0.0:
            raise ValueError("Router selection weights must be non-negative")


def load_router_config(
    path: str | Path = "config/router.yaml",
) -> tuple[RouterSettings, tuple[ExpertSpec, ...]]:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        payload: dict[str, Any] = yaml.safe_load(handle) or {}
    selection = payload.get("selection")
    if not isinstance(selection, dict):
        raise ValueError(f"Missing selection mapping in {config_path}")
    settings = RouterSettings(
        preferred_models=tuple(str(value) for value in selection.get("preferred_models", [])),
        latency_weight=float(selection.get("latency_weight", 0.0)),
        compute_weight=float(selection.get("compute_weight", 0.0)),
    )
    specs = load_expert_specs(config_path)
    known = {spec.model_id for spec in specs}
    unknown_preferences = set(settings.preferred_models).difference(known)
    if unknown_preferences:
        raise ValueError(
            "preferred_models references unknown experts: "
            + ",".join(sorted(unknown_preferences))
        )
    return settings, specs
