"""Immutable contracts for Phase-2 cold-start context estimation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.router.metadata import AssetMetadata


@dataclass(frozen=True)
class FeatureObservation:
    name: str
    value: float | None
    effective_n: int

    def __post_init__(self) -> None:
        if self.effective_n < 0:
            raise ValueError("FeatureObservation.effective_n must be non-negative")


@dataclass(frozen=True)
class LocalFeatureEstimate:
    symbol: str
    as_of: pd.Timestamp
    history_days: int
    first_visible_date: pd.Timestamp | None
    observations: tuple[FeatureObservation, ...]

    def get(self, name: str) -> FeatureObservation | None:
        return next((value for value in self.observations if value.name == name), None)

    def values(self) -> dict[str, float | None]:
        return {value.name: value.value for value in self.observations}


@dataclass(frozen=True)
class AssetProfile:
    metadata: AssetMetadata
    estimate: LocalFeatureEstimate


@dataclass(frozen=True)
class AssetEmbedding:
    symbol: str
    feature_names: tuple[str, ...]
    values: tuple[float, ...]
    unknown_category_count: int
    missing_numeric_count: int


@dataclass(frozen=True)
class PeerSelection:
    target_symbol: str
    peer_symbols: tuple[str, ...]
    weights: tuple[float, ...]
    distances: tuple[float, ...]
    hierarchy_level: str
    ood_score: float

    def __post_init__(self) -> None:
        lengths = {len(self.peer_symbols), len(self.weights), len(self.distances)}
        if len(lengths) != 1:
            raise ValueError("PeerSelection tuple lengths differ")
        if self.weights and abs(sum(self.weights) - 1.0) > 1e-6:
            raise ValueError("PeerSelection weights must sum to one")


@dataclass(frozen=True)
class FeaturePrior:
    name: str
    mean: float
    variance: float
    peer_count: int


@dataclass(frozen=True)
class FeaturePosterior:
    symbol: str
    as_of: pd.Timestamp
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    effective_n: tuple[int, ...]
    own_weights: tuple[float, ...]
    missing_mask: tuple[bool, ...]
    peer_group_id: str
    peer_symbols: tuple[str, ...]
    ood_score: float
    history_days: int

    def __post_init__(self) -> None:
        lengths = {
            len(self.feature_names),
            len(self.means),
            len(self.stds),
            len(self.effective_n),
            len(self.own_weights),
            len(self.missing_mask),
        }
        if len(lengths) != 1:
            raise ValueError("FeaturePosterior tuple lengths differ")
        if any(not 0.0 <= value <= 1.0 for value in self.own_weights):
            raise ValueError("FeaturePosterior own_weights must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        features = {
            name: {
                "mean": mean,
                "std": std,
                "effective_n": n_eff,
                "own_weight": own_weight,
                "was_missing": missing,
            }
            for name, mean, std, n_eff, own_weight, missing in zip(
                self.feature_names,
                self.means,
                self.stds,
                self.effective_n,
                self.own_weights,
                self.missing_mask,
                strict=True,
            )
        }
        return {
            "symbol": self.symbol,
            "as_of": self.as_of.isoformat(),
            "history_days": self.history_days,
            "peer_group_id": self.peer_group_id,
            "peer_symbols": list(self.peer_symbols),
            "ood_score": self.ood_score,
            "features": features,
        }


@dataclass(frozen=True)
class ColdStartContext:
    metadata: AssetMetadata
    local_estimate: LocalFeatureEstimate
    peer_selection: PeerSelection
    posterior: FeaturePosterior
