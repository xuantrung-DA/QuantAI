"""Feature-specific empirical-Bayes shrinkage for noisy cold-start inputs."""

from __future__ import annotations

import math

import numpy as np

from core.router.cold_start_config import ColdStartSettings
from core.router.cold_start_types import (
    FeaturePosterior,
    FeaturePrior,
    LocalFeatureEstimate,
    PeerSelection,
)


class ReliabilityAwareFeatureEstimator:
    def __init__(self, settings: ColdStartSettings) -> None:
        self.settings = settings
        self._specs = {spec.name: spec for spec in settings.features}

    def estimate(
        self,
        local: LocalFeatureEstimate,
        selection: PeerSelection,
        priors: tuple[FeaturePrior, ...],
    ) -> FeaturePosterior:
        priors_by_name = {prior.name: prior for prior in priors}
        names: list[str] = []
        means: list[float] = []
        stds: list[float] = []
        effective_ns: list[int] = []
        own_weights: list[float] = []
        missing_mask: list[bool] = []

        for spec in self.settings.features:
            observation = local.get(spec.name)
            own_value = observation.value if observation is not None else None
            n_eff = observation.effective_n if observation is not None else 0
            own_missing = own_value is None or not math.isfinite(own_value)
            prior = priors_by_name.get(spec.name)

            if prior is None:
                if own_missing:
                    mean, std, own_weight = np.nan, np.inf, 0.0
                else:
                    mean, std, own_weight = float(own_value), np.inf, 1.0
            elif own_missing:
                mean = prior.mean
                std = math.sqrt(prior.variance)
                own_weight = 0.0
            else:
                own_weight = float(n_eff / (n_eff + spec.prior_strength))
                mean = own_weight * float(own_value) + (1.0 - own_weight) * prior.mean
                prior_variance = max(prior.variance, self.settings.peer.variance_floor)
                observation_variance = prior_variance * spec.prior_strength / max(n_eff, 1)
                gaussian_posterior_variance = 1.0 / (
                    1.0 / prior_variance + 1.0 / observation_variance
                )
                disagreement_variance = (
                    own_weight
                    * (1.0 - own_weight)
                    * (float(own_value) - prior.mean) ** 2
                )
                std = math.sqrt(max(gaussian_posterior_variance + disagreement_variance, 0.0))

            names.append(spec.name)
            means.append(float(mean))
            stds.append(float(std))
            effective_ns.append(int(n_eff))
            own_weights.append(float(own_weight))
            missing_mask.append(bool(own_missing))

        return FeaturePosterior(
            symbol=local.symbol,
            as_of=local.as_of,
            feature_names=tuple(names),
            means=tuple(means),
            stds=tuple(stds),
            effective_n=tuple(effective_ns),
            own_weights=tuple(own_weights),
            missing_mask=tuple(missing_mask),
            peer_group_id=selection.hierarchy_level,
            peer_symbols=selection.peer_symbols,
            ood_score=selection.ood_score,
            history_days=local.history_days,
        )
