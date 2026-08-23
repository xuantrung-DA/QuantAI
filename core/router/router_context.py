"""Leakage-safe input representation for the learned hard router."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from core.router.cold_start_types import ColdStartContext, FeaturePosterior


@dataclass(frozen=True)
class RouterModelInput:
    """Model input plus audit identity; ticker identity is not a model feature."""

    symbol: str
    as_of: pd.Timestamp
    horizon: int
    feature_names: tuple[str, ...]
    feature_values: tuple[float, ...]
    categorical_context: tuple[tuple[str, str], ...]
    ood_score: float

    def __post_init__(self) -> None:
        if len(self.feature_names) != len(self.feature_values):
            raise ValueError("Router feature names/values differ in length")
        if "symbol" in self.feature_names or any(name == "symbol" for name, _ in self.categorical_context):
            raise ValueError("Ticker identity must not be a learned-router feature")
        values = np.asarray(self.feature_values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Router numeric features must be finite")

    def numeric_row(self) -> dict[str, float]:
        return dict(zip(self.feature_names, self.feature_values, strict=True))


class RouterContextEncoder:
    """Flatten posterior mean/reliability without leaking ticker identity."""

    @staticmethod
    def encode_posterior(
        posterior: FeaturePosterior,
        horizon: int,
        categorical_context: tuple[tuple[str, str], ...],
    ) -> RouterModelInput:
        if horizon < 1:
            raise ValueError("horizon must be positive")
        names: list[str] = []
        values: list[float] = []
        for name, mean, std, n_eff, own_weight, missing in zip(
            posterior.feature_names,
            posterior.means,
            posterior.stds,
            posterior.effective_n,
            posterior.own_weights,
            posterior.missing_mask,
            strict=True,
        ):
            names.extend((f"{name}__mean", f"{name}__std", f"{name}__log_n", f"{name}__own_weight", f"{name}__missing"))
            values.extend((float(mean), float(std), math.log1p(n_eff), float(own_weight), float(missing)))
        names.extend(("history_days__log", "horizon__log", "ood_score"))
        values.extend((math.log1p(posterior.history_days), math.log1p(horizon), float(posterior.ood_score)))
        return RouterModelInput(
            symbol=posterior.symbol,
            as_of=posterior.as_of,
            horizon=horizon,
            feature_names=tuple(names),
            feature_values=tuple(values),
            categorical_context=categorical_context,
            ood_score=float(posterior.ood_score),
        )

    def encode(self, context: ColdStartContext, horizon: int) -> RouterModelInput:
        metadata = context.metadata
        categories = (
            ("asset_class", metadata.asset_class),
            ("sector", metadata.sector),
            ("industry", metadata.industry),
            ("region", metadata.region),
            ("exchange", metadata.exchange),
            ("market_cap_tier", metadata.market_cap_tier),
        )
        return self.encode_posterior(context.posterior, horizon, categories)
