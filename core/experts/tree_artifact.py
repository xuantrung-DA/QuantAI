"""Lazy-loadable inference adapter combining tree regression and binary artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.experts.base import ExpertInput, ExpertPrediction
from core.experts.specs import ExpertSpec
from core.training.artifacts import load_tree_bundle
from core.training.lineage import canonical_sha256, sha256_file


class TreeArtifactExpert:
    def __init__(
        self,
        spec: ExpertSpec,
        regression_bundle_path: str | Path,
        binary_bundle_path: str | Path,
    ) -> None:
        self._spec = spec
        self.regression_path = Path(regression_bundle_path)
        self.binary_path = Path(binary_bundle_path)
        self.regression = load_tree_bundle(self.regression_path)
        self.binary = load_tree_bundle(self.binary_path)
        if self.regression["objective"] != "regression" or self.binary["objective"] != "binary":
            raise ValueError("TreeArtifactExpert requires regression and binary bundles")
        for key in ("model_name", "horizon", "features"):
            if self.regression[key] != self.binary[key]:
                raise ValueError(f"Tree bundle mismatch: {key}")
        if self.regression["model_name"] != spec.model_id:
            raise ValueError("Artifact model does not match expert spec")
        self.model_version = canonical_sha256(
            [sha256_file(self.regression_path), sha256_file(self.binary_path)]
        )[:16]

    @property
    def spec(self) -> ExpertSpec:
        return self._spec

    def predict(self, request: ExpertInput) -> ExpertPrediction:
        if request.horizon != int(self.regression["horizon"]):
            raise ValueError("Requested horizon does not match artifact")
        features = tuple(self.regression["features"])
        missing = set(features) - set(request.history.columns)
        if missing:
            raise KeyError(f"Expert input missing features: {sorted(missing)}")
        row = request.history.sort_values("date").iloc[[-1]].loc[:, features].astype("float32")
        regression_value = np.asarray(self.regression["model"].predict(row), dtype=float)
        target_scaler = self.regression.get("target_scaler")
        if target_scaler is not None:
            regression_value = target_scaler.inverse_transform(regression_value)
        expected_return = float(regression_value[0])
        raw_probability = float(
            np.asarray(self.binary["model"].predict_proba(row), dtype=float)[0, 1]
        )
        calibrator = self.binary.get("calibrator")
        probability = (
            float(calibrator.predict(np.array([raw_probability]))[0])
            if calibrator is not None
            else raw_probability
        )
        uncertainty = self.regression.get("uncertainty")
        if uncertainty is None:
            raise ValueError("Regression artifact has no uncertainty estimator")
        volatility_feature = uncertainty.feature_name
        if volatility_feature not in row:
            raise KeyError(f"Missing uncertainty feature: {volatility_feature}")
        predicted_std = float(uncertainty.predict(row[volatility_feature].to_numpy())[0])
        trained_until = max(
            pd.Timestamp(self.regression["trained_until"]),
            pd.Timestamp(self.binary["trained_until"]),
        )
        return ExpertPrediction(
            symbol=request.symbol,
            as_of=request.as_of,
            horizon=request.horizon,
            expected_return=expected_return,
            probability_up=float(np.clip(probability, 0.0, 1.0)),
            predicted_std=predicted_std,
            model_id=self.spec.model_id,
            model_version=self.model_version,
            trained_until=trained_until,
        )
