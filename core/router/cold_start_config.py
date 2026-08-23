"""Configuration for Phase-2 peer transfer and feature shrinkage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class ColdStartFeatureSpec:
    name: str
    window: int
    minimum_observations: int
    prior_strength: float

    def __post_init__(self) -> None:
        if self.window < 2 or self.minimum_observations < 2:
            raise ValueError("Cold-start feature windows/minimums must be at least two")
        if self.minimum_observations > self.window:
            raise ValueError("minimum_observations must not exceed window")
        if self.prior_strength <= 0.0:
            raise ValueError("prior_strength must be positive")


@dataclass(frozen=True)
class PeerSettings:
    minimum_peers: int
    neighbors: int
    minimum_peer_history: int
    maximum_peer_history: int
    variance_floor: float
    categorical_fields: tuple[str, ...]
    numeric_features: tuple[str, ...]
    hierarchy_penalties: tuple[tuple[str, float], ...]

    def penalty(self, level: str) -> float:
        values = dict(self.hierarchy_penalties)
        return values[level]


@dataclass(frozen=True)
class ColdStartSettings:
    benchmark: str
    pseudo_ipo_ages: tuple[int, ...]
    features: tuple[ColdStartFeatureSpec, ...]
    peer: PeerSettings


def load_cold_start_config(
    path: str | Path = "config/cold_start.yaml",
) -> ColdStartSettings:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        payload: dict[str, Any] = yaml.safe_load(handle) or {}
    features = tuple(
        ColdStartFeatureSpec(
            name=str(raw["name"]),
            window=int(raw["window"]),
            minimum_observations=int(raw["minimum_observations"]),
            prior_strength=float(raw["prior_strength"]),
        )
        for raw in payload.get("features", [])
    )
    if not features or len({feature.name for feature in features}) != len(features):
        raise ValueError("Cold-start features must be non-empty and unique")
    peer_raw = payload.get("peer", {})
    penalties = tuple(
        (str(key), float(value))
        for key, value in peer_raw.get("hierarchy_penalties", {}).items()
    )
    peer = PeerSettings(
        minimum_peers=int(peer_raw["minimum_peers"]),
        neighbors=int(peer_raw["neighbors"]),
        minimum_peer_history=int(peer_raw["minimum_peer_history"]),
        maximum_peer_history=int(peer_raw["maximum_peer_history"]),
        variance_floor=float(peer_raw.get("variance_floor", 1e-8)),
        categorical_fields=tuple(str(value) for value in peer_raw["categorical_fields"]),
        numeric_features=tuple(str(value) for value in peer_raw["numeric_features"]),
        hierarchy_penalties=penalties,
    )
    if peer.minimum_peers < 1 or peer.neighbors < peer.minimum_peers:
        raise ValueError("neighbors must be >= minimum_peers >= 1")
    if peer.minimum_peer_history < 2 or peer.maximum_peer_history < peer.minimum_peer_history:
        raise ValueError("Invalid peer history bounds")
    required_levels = {"sector", "asset_region", "asset_class", "global"}
    if set(dict(penalties)) != required_levels:
        raise ValueError("hierarchy_penalties must define sector/asset_region/asset_class/global")
    ages = tuple(int(value) for value in payload.get("pseudo_ipo_ages", []))
    if not ages or any(value < 2 for value in ages):
        raise ValueError("pseudo_ipo_ages must contain integers >= 2")
    return ColdStartSettings(
        benchmark=str(payload.get("benchmark", "SPY")).upper(),
        pseudo_ipo_ages=ages,
        features=features,
        peer=peer,
    )
