"""Hierarchical peer selection, OOD scoring and empirical peer priors."""

from __future__ import annotations

import math

import numpy as np

from core.router.cold_start_config import PeerSettings
from core.router.cold_start_types import (
    AssetProfile,
    FeaturePrior,
    PeerSelection,
)
from core.router.embedding import CrossSectionalEmbedder


class HierarchicalPeerSelector:
    def __init__(self, settings: PeerSettings) -> None:
        self.settings = settings

    def _pool(
        self, target: AssetProfile, candidates: tuple[AssetProfile, ...]
    ) -> tuple[str, tuple[AssetProfile, ...]]:
        metadata = target.metadata
        levels = (
            (
                "sector",
                tuple(
                    profile
                    for profile in candidates
                    if profile.metadata.asset_class == metadata.asset_class
                    and profile.metadata.sector == metadata.sector
                ),
            ),
            (
                "asset_region",
                tuple(
                    profile
                    for profile in candidates
                    if profile.metadata.asset_class == metadata.asset_class
                    and profile.metadata.region == metadata.region
                ),
            ),
            (
                "asset_class",
                tuple(
                    profile
                    for profile in candidates
                    if profile.metadata.asset_class == metadata.asset_class
                ),
            ),
            ("global", candidates),
        )
        for name, pool in levels:
            if len(pool) >= self.settings.minimum_peers:
                return name, pool
        raise ValueError("Not enough eligible peer profiles")

    def select(
        self, target: AssetProfile, candidates: tuple[AssetProfile, ...]
    ) -> PeerSelection:
        candidates = tuple(
            profile
            for profile in candidates
            if profile.metadata.symbol != target.metadata.symbol
            and profile.estimate.history_days >= self.settings.minimum_peer_history
        )
        if len(candidates) < self.settings.minimum_peers:
            raise ValueError("Not enough non-target peers with sufficient history")
        level, pool = self._pool(target, candidates)
        embedder = CrossSectionalEmbedder(
            self.settings.categorical_fields, self.settings.numeric_features
        ).fit(candidates)
        target_embedding = embedder.transform(target)
        ranked = sorted(
            (
                (embedder.distance(target_embedding, embedder.transform(profile)), profile)
                for profile in pool
            ),
            key=lambda value: (value[0], value[1].metadata.symbol),
        )[: self.settings.neighbors]
        distances = tuple(float(value[0]) for value in ranked)
        raw_weights = np.exp(-np.asarray(distances, dtype=float))
        if not np.isfinite(raw_weights).all() or raw_weights.sum() <= 0.0:
            raw_weights = np.ones(len(ranked), dtype=float)
        weights = tuple(float(value) for value in raw_weights / raw_weights.sum())
        dimension_penalty = (
            target_embedding.unknown_category_count / max(len(self.settings.categorical_fields), 1)
            + target_embedding.missing_numeric_count / max(len(self.settings.numeric_features), 1)
        ) * 0.15
        nearest = distances[0] if distances else 1.0
        ood_score = float(
            min(2.0, nearest + self.settings.penalty(level) + dimension_penalty)
        )
        return PeerSelection(
            target_symbol=target.metadata.symbol,
            peer_symbols=tuple(value[1].metadata.symbol for value in ranked),
            weights=weights,
            distances=distances,
            hierarchy_level=level,
            ood_score=ood_score,
        )


class PeerPriorBuilder:
    def __init__(self, variance_floor: float = 1e-8) -> None:
        if variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        self.variance_floor = variance_floor

    def build(
        self,
        selection: PeerSelection,
        profiles: tuple[AssetProfile, ...],
        feature_names: tuple[str, ...],
    ) -> tuple[FeaturePrior, ...]:
        profiles_by_symbol = {profile.metadata.symbol: profile for profile in profiles}
        selected_weights = dict(zip(selection.peer_symbols, selection.weights, strict=True))
        priors: list[FeaturePrior] = []
        for name in feature_names:
            values: list[float] = []
            weights: list[float] = []
            for symbol in selection.peer_symbols:
                observation = profiles_by_symbol[symbol].estimate.get(name)
                if (
                    observation is not None
                    and observation.value is not None
                    and math.isfinite(observation.value)
                ):
                    values.append(float(observation.value))
                    weights.append(selected_weights[symbol])
            if not values:
                continue
            weight_array = np.asarray(weights, dtype=float)
            weight_array /= weight_array.sum()
            value_array = np.asarray(values, dtype=float)
            mean = float(np.sum(weight_array * value_array))
            variance = float(np.sum(weight_array * np.square(value_array - mean)))
            priors.append(
                FeaturePrior(
                    name=name,
                    mean=mean,
                    variance=max(variance, self.variance_floor),
                    peer_count=len(values),
                )
            )
        return tuple(priors)
