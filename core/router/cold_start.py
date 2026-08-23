"""Build cold-start router context and simulate pseudo-IPO histories."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from core.router.cold_features import ColdStartFeatureExtractor
from core.router.cold_start_config import ColdStartSettings
from core.router.cold_start_types import AssetProfile, ColdStartContext
from core.router.metadata import PointInTimeMetadataStore
from core.router.peers import HierarchicalPeerSelector, PeerPriorBuilder
from core.router.shrinkage import ReliabilityAwareFeatureEstimator


class ColdStartContextBuilder:
    def __init__(
        self,
        raw_market: pd.DataFrame,
        metadata_store: PointInTimeMetadataStore,
        settings: ColdStartSettings,
    ) -> None:
        self.metadata_store = metadata_store
        self.settings = settings
        self.extractor = ColdStartFeatureExtractor(raw_market, settings)
        self.peer_selector = HierarchicalPeerSelector(settings.peer)
        self.prior_builder = PeerPriorBuilder(settings.peer.variance_floor)
        self.feature_estimator = ReliabilityAwareFeatureEstimator(settings)

    @lru_cache(maxsize=256)
    def _peer_profiles(
        self, target_symbol: str, as_of: pd.Timestamp
    ) -> tuple[AssetProfile, ...]:
        profiles: list[AssetProfile] = []
        for metadata in self.metadata_store.active(as_of):
            if metadata.symbol == target_symbol:
                continue
            estimate = self.extractor.extract(
                symbol=metadata.symbol,
                as_of=as_of,
                visible_days=self.settings.peer.maximum_peer_history,
                benchmark=metadata.benchmark,
            )
            if estimate.history_days >= self.settings.peer.minimum_peer_history:
                profiles.append(AssetProfile(metadata=metadata, estimate=estimate))
        return tuple(profiles)

    def build(
        self,
        symbol: str,
        as_of: pd.Timestamp,
        visible_days: int,
    ) -> ColdStartContext:
        if visible_days < 0:
            raise ValueError("visible_days must be non-negative")
        symbol = symbol.upper()
        metadata = self.metadata_store.get(symbol, as_of)
        local = self.extractor.extract(
            symbol=symbol,
            as_of=as_of,
            visible_days=visible_days,
            benchmark=metadata.benchmark,
        )
        target = AssetProfile(metadata=metadata, estimate=local)
        peer_profiles = self._peer_profiles(symbol, as_of)
        selection = self.peer_selector.select(target, peer_profiles)
        priors = self.prior_builder.build(
            selection=selection,
            profiles=peer_profiles,
            feature_names=tuple(spec.name for spec in self.settings.features),
        )
        posterior = self.feature_estimator.estimate(local, selection, priors)
        return ColdStartContext(
            metadata=metadata,
            local_estimate=local,
            peer_selection=selection,
            posterior=posterior,
        )


class PseudoIPOSimulator:
    def __init__(self, context_builder: ColdStartContextBuilder) -> None:
        self.context_builder = context_builder

    def simulate(
        self,
        symbol: str,
        as_of: pd.Timestamp,
        ages: tuple[int, ...] | None = None,
    ) -> tuple[ColdStartContext, ...]:
        requested_ages = ages or self.context_builder.settings.pseudo_ipo_ages
        full_history = self.context_builder.extractor.history(symbol, as_of, visible_days=None)
        feasible = tuple(age for age in requested_ages if age <= len(full_history))
        if not feasible:
            raise ValueError(f"No requested pseudo-IPO age is feasible for {symbol}")
        return tuple(
            self.context_builder.build(symbol=symbol, as_of=as_of, visible_days=age)
            for age in feasible
        )
