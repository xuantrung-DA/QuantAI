from __future__ import annotations

import pandas as pd
import pytest

from core.predictions.oof_store import OOFPredictionStore, OOFSchemaError


def sample_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "as_of": ["2024-02-01", "2024-02-02"],
            "symbol": ["NEW", "NEW"],
            "horizon": [5, 5],
            "pseudo_age": [20, 20],
            "model_id": ["xgb", "lgbm"],
            "model_version": ["mock", "mock"],
            "trained_until": ["2024-01-15", "2024-01-15"],
            "time_fold_id": ["time_000", "time_000"],
            "asset_fold_id": ["asset_000", "asset_000"],
            "expected_return": [0.02, -0.01],
            "probability_up": [0.7, 0.4],
            "predicted_std": [0.1, 0.2],
            "realized_return": [0.01, 0.03],
            "realized_up": [1, 1],
            "inference_latency_ms": [3.0, 2.0],
            "compute_cost": [1.0, 0.8],
            "feature_version": ["v1", "v1"],
            "data_version": ["v1", "v1"],
            "training_universe_hash": ["abc", "abc"],
        }
    )
    return OOFPredictionStore.compute_losses(frame)


def test_oof_loss_and_atomic_parquet_roundtrip(tmp_path) -> None:
    frame = sample_frame()
    store = OOFPredictionStore(tmp_path / "oof.parquet")
    manifest = store.write(frame)
    loaded = store.read()
    assert manifest["rows"] == 2
    assert store.manifest_path.exists()
    assert len(loaded) == 2
    assert loaded.loc[0, "regression_loss"] == pytest.approx(0.00005)
    assert set(manifest["models"]) == {"lgbm", "xgb"}


def test_oof_rejects_duplicate_key() -> None:
    row = sample_frame().iloc[[0]]
    with pytest.raises(OOFSchemaError, match="Duplicate"):
        OOFPredictionStore.validate(pd.concat([row, row], ignore_index=True))


def test_oof_rejects_future_training_and_invalid_probability() -> None:
    frame = sample_frame()
    frame.loc[0, "trained_until"] = frame.loc[0, "as_of"]
    with pytest.raises(OOFSchemaError, match="strictly earlier"):
        OOFPredictionStore.validate(frame)
    frame = sample_frame()
    frame.loc[0, "probability_up"] = 1.1
    with pytest.raises(OOFSchemaError, match="probability_up"):
        OOFPredictionStore.validate(frame)


def test_training_universe_hash_is_order_invariant() -> None:
    assert OOFPredictionStore.training_universe_hash(["A", "B"]) == OOFPredictionStore.training_universe_hash(["b", "a", "A"])
