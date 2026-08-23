from __future__ import annotations

import hashlib
import json

import joblib
import lightgbm as lgb
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from core.api.app import create_app
from core.serving.export_tree import export_tree_pair
from core.serving.native_tree import NativeTreeRuntime
from core.serving.registry import ServingRegistryError, load_active_registry
from core.training.metrics import ProbabilityCalibrator, ResidualUncertainty


def test_api_fails_closed_without_promoted_model() -> None:
    client = TestClient(create_app())
    live = client.get("/health/live")
    ready = client.get("/health/ready")
    prediction = client.post("/v1/predict", json={"symbol": "SPY", "horizon": 1})
    assert live.status_code == 200
    assert ready.status_code == 503
    assert prediction.status_code == 503
    assert prediction.json()["detail"] == "No model promoted for serving"
    assert client.get("/metrics").status_code == 200


def test_serving_registry_rejects_joblib_and_verifies_safe_checksum(tmp_path) -> None:
    artifact = tmp_path / "model.json"
    artifact.write_text("{}", encoding="utf-8")
    registry = tmp_path / "registry.json"
    payload = {
        "schema_version": 1,
        "status": "active",
        "version": "test",
        "artifacts": [
            {
                "path": str(artifact),
                "format": "joblib",
                "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            }
        ],
    }
    registry.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ServingRegistryError, match="Unsafe serving format"):
        load_active_registry(registry)
    payload["artifacts"][0]["format"] = "xgboost_json"
    registry.write_text(json.dumps(payload), encoding="utf-8")
    assert load_active_registry(registry)["version"] == "test"


def test_native_lightgbm_export_and_candidate_runtime_parity(tmp_path, monkeypatch) -> None:
    rng = np.random.default_rng(7)
    features = ("feature_a", "volatility_20")
    x = rng.normal(size=(120, 2))
    y_regression = 0.01 * x[:, 0] - 0.005 * x[:, 1]
    y_binary = (y_regression > 0).astype(int)
    regression_model = lgb.LGBMRegressor(n_estimators=12, verbosity=-1).fit(x, y_regression)
    binary_model = lgb.LGBMClassifier(n_estimators=12, verbosity=-1).fit(x, y_binary)
    common = {
        "features": features,
        "horizon": 5,
        "model_name": "lightgbm",
        "trained_until": "2024-01-01T00:00:00",
    }
    regression_dir = tmp_path / "regression"
    binary_dir = tmp_path / "binary"
    regression_dir.mkdir()
    binary_dir.mkdir()
    regression_bundle = regression_dir / "bundle.joblib"
    binary_bundle = binary_dir / "bundle.joblib"
    joblib.dump(
        {
            **common,
            "objective": "regression",
            "model": regression_model,
            "calibrator": None,
            "target_scaler": None,
            "uncertainty": ResidualUncertainty(0.02, 0.20, 0.001, "volatility_20"),
        },
        regression_bundle,
    )
    joblib.dump(
        {
            **common,
            "objective": "binary",
            "model": binary_model,
            "calibrator": ProbabilityCalibrator("none"),
            "target_scaler": None,
            "uncertainty": None,
        },
        binary_bundle,
    )
    manifest = {
        "serving_eligible": True,
        "time_fold_id": "time_test",
        "asset_fold_id": "asset_test",
    }
    (regression_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (binary_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "native"
    export_tree_pair(
        regression_bundle,
        binary_bundle,
        output_root=output,
        plan_sha256="c" * 64,
        supported_symbols=["AAA"],
    )
    runtime = NativeTreeRuntime.from_registry(output / "candidate_registry.json", allow_candidate=True)
    row = {"feature_a": 0.3, "volatility_20": 0.2}
    prediction = runtime.predict(row)
    expected = float(regression_model.predict([[0.3, 0.2]])[0])
    probability = float(binary_model.predict_proba([[0.3, 0.2]])[0, 1])
    assert prediction.expected_return == pytest.approx(expected, abs=1e-10)
    assert prediction.probability_up == pytest.approx(probability, abs=1e-10)
    assert prediction.predicted_std == pytest.approx(0.02)
    assert prediction.horizon == 5

    registry_path = output / "candidate_registry.json"
    registry_payload = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_payload["status"] = "active"
    registry_path.write_text(json.dumps(registry_payload), encoding="utf-8")
    import core.api.app as api_module

    monkeypatch.setattr(
        api_module,
        "_serving_config",
        lambda: {
            "schema_version": 1,
            "environment": "test",
            "active_model_registry": str(registry_path),
            "require_api_key": False,
            "api_key_environment_variable": "QUANTAI_API_KEY",
            "allowed_origins": ["http://localhost:5173"],
            "maximum_request_bytes": 1048576,
            "prediction_enabled": True,
            "broker_execution_enabled": False,
        },
    )
    api_module._native_runtime.cache_clear()
    client = TestClient(api_module.create_app())
    assert client.get("/health/ready").status_code == 200
    response = client.post(
        "/v1/predict",
        json={
            "symbol": "AAA",
            "horizon": 5,
            "as_of": "2024-02-01T00:00:00",
            "features": row,
        },
    )
    assert response.status_code == 200
    assert response.json()["expected_return"] == pytest.approx(expected, abs=1e-10)
    assert response.json()["execution_enabled"] is False
