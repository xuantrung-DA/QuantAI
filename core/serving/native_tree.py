"""Safe native XGBoost/LightGBM inference without pickle deserialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from core.serving.registry import load_registry
from core.training.lineage import canonical_sha256


@dataclass(frozen=True)
class NativePrediction:
    expected_return: float
    probability_up: float
    predicted_std: float
    model_id: str
    model_version: str
    horizon: int
    trained_until: str


class NativeTreeRuntime:
    def __init__(self, registry: dict[str, Any]) -> None:
        artifacts = {item["role"]: item for item in registry["artifacts"]}
        required = {"regression_model", "binary_model", "metadata"}
        if set(artifacts) != required:
            raise ValueError(f"Native tree registry roles must equal {sorted(required)}")
        self.registry = registry
        self.metadata = json.loads(Path(artifacts["metadata"]["path"]).read_text(encoding="utf-8"))
        self.features = tuple(self.metadata["features"])
        self.model_name = str(self.metadata["model_name"])
        self.horizon = int(self.metadata["horizon"])
        if self.model_name == "lightgbm":
            if artifacts["regression_model"]["format"] != "lightgbm_text" or artifacts["binary_model"]["format"] != "lightgbm_text":
                raise ValueError("LightGBM runtime requires text model artifacts")
            self.regression = lgb.Booster(model_file=str(artifacts["regression_model"]["path"]))
            self.binary = lgb.Booster(model_file=str(artifacts["binary_model"]["path"]))
        elif self.model_name == "xgboost":
            import xgboost as xgb

            if artifacts["regression_model"]["format"] != "xgboost_json" or artifacts["binary_model"]["format"] != "xgboost_json":
                raise ValueError("XGBoost runtime requires JSON model artifacts")
            self.regression = xgb.Booster()
            self.regression.load_model(str(artifacts["regression_model"]["path"]))
            self.binary = xgb.Booster()
            self.binary.load_model(str(artifacts["binary_model"]["path"]))
        else:
            raise ValueError(f"Unsupported native model: {self.model_name}")
        self.model_version = canonical_sha256(
            [item["sha256"] for item in registry["artifacts"]]
        )[:16]

    @classmethod
    def from_registry(cls, path: str | Path, *, allow_candidate: bool = False) -> "NativeTreeRuntime":
        registry = load_registry(path, required_status=None if allow_candidate else "active")
        if registry["status"] == "retired":
            raise ValueError("Retired models cannot be loaded")
        return cls(registry)

    def predict(self, features: dict[str, float | None]) -> NativePrediction:
        missing = set(self.features).difference(features)
        if missing:
            raise KeyError(f"Missing model features: {sorted(missing)}")
        row = np.asarray(
            [[np.nan if features[name] is None else float(features[name]) for name in self.features]],
            dtype=np.float32,
        )
        if np.isinf(row).any():
            raise ValueError("Model features cannot be infinite")
        if self.model_name == "lightgbm":
            regression_raw = float(self.regression.predict(row)[0])
            probability_raw = float(self.binary.predict(row)[0])
        else:
            import xgboost as xgb

            matrix = xgb.DMatrix(row, feature_names=list(self.features))
            regression_raw = float(self.regression.predict(matrix)[0])
            probability_raw = float(self.binary.predict(matrix)[0])
        scaler = self.metadata.get("target_scaler")
        expected_return = (
            regression_raw * float(scaler["scale"]) + float(scaler["center"])
            if scaler is not None
            else regression_raw
        )
        calibration = self.metadata.get("calibration", {"method": "none"})
        probability_raw = float(np.clip(probability_raw, 1e-6, 1.0 - 1e-6))
        if calibration.get("method") == "platt":
            logit = np.log(probability_raw / (1.0 - probability_raw))
            calibrated_logit = float(calibration["coef"]) * logit + float(calibration["intercept"])
            probability = 1.0 / (1.0 + np.exp(-np.clip(calibrated_logit, -30.0, 30.0)))
        else:
            probability = probability_raw
        uncertainty = self.metadata["uncertainty"]
        volatility_value = features[uncertainty["feature_name"]]
        volatility = float(volatility_value) if volatility_value is not None else float("nan")
        ratio = (
            volatility / float(uncertainty["reference_volatility"])
            if np.isfinite(volatility)
            else 1.0
        )
        predicted_std = max(
            float(uncertainty["residual_std"]) * float(np.clip(ratio, 0.5, 3.0)),
            float(uncertainty["floor"]),
        )
        return NativePrediction(
            expected_return=float(expected_return),
            probability_up=float(np.clip(probability, 0.0, 1.0)),
            predicted_std=float(predicted_std),
            model_id=self.model_name,
            model_version=self.model_version,
            horizon=self.horizon,
            trained_until=str(self.metadata["trained_until"]),
        )
