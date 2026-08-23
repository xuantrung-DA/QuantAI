"""Cross-sectional embeddings for heterogeneous asset peer comparison."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.router.cold_start_types import AssetEmbedding, AssetProfile


UNKNOWN = "__unknown__"


@dataclass(frozen=True)
class _NumericScale:
    median: float
    scale: float


class CrossSectionalEmbedder:
    def __init__(
        self,
        categorical_fields: tuple[str, ...],
        numeric_features: tuple[str, ...],
    ) -> None:
        self.categorical_fields = categorical_fields
        self.numeric_features = numeric_features
        self._categories: dict[str, tuple[str, ...]] = {}
        self._numeric_scales: dict[str, _NumericScale] = {}
        self._fitted = False

    def fit(self, profiles: tuple[AssetProfile, ...]) -> "CrossSectionalEmbedder":
        if not profiles:
            raise ValueError("CrossSectionalEmbedder requires reference profiles")
        self._categories = {}
        for field in self.categorical_fields:
            values = sorted({str(getattr(profile.metadata, field)) for profile in profiles})
            self._categories[field] = tuple([*values, UNKNOWN])
        self._numeric_scales = {}
        for feature in self.numeric_features:
            values = [
                observation.value
                for profile in profiles
                if (observation := profile.estimate.get(feature)) is not None
                and observation.value is not None
                and np.isfinite(observation.value)
            ]
            if values:
                array = np.asarray(values, dtype=float)
                median = float(np.median(array))
                q25, q75 = np.quantile(array, [0.25, 0.75])
                scale = float(q75 - q25)
                if not np.isfinite(scale) or scale <= 1e-12:
                    scale = float(np.std(array))
                if not np.isfinite(scale) or scale <= 1e-12:
                    scale = 1.0
            else:
                median, scale = 0.0, 1.0
            self._numeric_scales[feature] = _NumericScale(median, scale)
        self._fitted = True
        return self

    def transform(self, profile: AssetProfile) -> AssetEmbedding:
        if not self._fitted:
            raise RuntimeError("CrossSectionalEmbedder must be fit before transform")
        names: list[str] = []
        values: list[float] = []
        unknown_count = 0
        for field in self.categorical_fields:
            actual = str(getattr(profile.metadata, field))
            categories = self._categories[field]
            encoded = actual if actual in categories else UNKNOWN
            unknown_count += int(encoded == UNKNOWN)
            for category in categories:
                names.append(f"{field}={category}")
                values.append(float(encoded == category))
        missing_count = 0
        for feature in self.numeric_features:
            observation = profile.estimate.get(feature)
            missing = (
                observation is None
                or observation.value is None
                or not np.isfinite(observation.value)
            )
            scale = self._numeric_scales[feature]
            standardized = 0.0 if missing else (float(observation.value) - scale.median) / scale.scale
            names.extend((feature, f"{feature}__missing"))
            values.extend((float(np.clip(standardized, -10.0, 10.0)), float(missing)))
            missing_count += int(missing)
        return AssetEmbedding(
            symbol=profile.metadata.symbol,
            feature_names=tuple(names),
            values=tuple(values),
            unknown_category_count=unknown_count,
            missing_numeric_count=missing_count,
        )

    @staticmethod
    def distance(left: AssetEmbedding, right: AssetEmbedding) -> float:
        if left.feature_names != right.feature_names:
            raise ValueError("Cannot compare embeddings with different schemas")
        left_values = np.asarray(left.values, dtype=float)
        right_values = np.asarray(right.values, dtype=float)
        return float(np.linalg.norm(left_values - right_values) / np.sqrt(len(left_values)))
