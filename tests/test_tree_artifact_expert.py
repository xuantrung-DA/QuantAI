from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from core.experts.base import ExpertInput
from core.experts.specs import ExpertSpec
from core.experts.tree_artifact import TreeArtifactExpert
from core.training.metrics import ResidualUncertainty


class DummyRegressor:
    def predict(self, frame):
        return np.full(len(frame), 0.012)


class DummyClassifier:
    def predict_proba(self, frame):
        return np.column_stack([np.full(len(frame), 0.3), np.full(len(frame), 0.7)])


def test_tree_artifacts_combine_into_expert_prediction(tmp_path) -> None:
    common = {
        "features": ("volatility_20",),
        "horizon": 5,
        "model_name": "xgboost",
        "trained_until": "2023-12-29",
    }
    regression = tmp_path / "regression.joblib"
    binary = tmp_path / "binary.joblib"
    joblib.dump(
        {
            **common,
            "objective": "regression",
            "model": DummyRegressor(),
            "calibrator": None,
            "uncertainty": ResidualUncertainty(0.02, 0.1, 1e-4, "volatility_20"),
        },
        regression,
    )
    joblib.dump(
        {
            **common,
            "objective": "binary",
            "model": DummyClassifier(),
            "calibrator": None,
            "uncertainty": None,
        },
        binary,
    )
    spec = ExpertSpec(
        model_id="xgboost",
        family="tree",
        version="test",
        minimum_history=20,
        input_lookback=1,
        required_features=("volatility_20",),
        supported_horizons=(5,),
        latency_ms=1.0,
        compute_cost=1.0,
        fallback_priority=1,
    )
    expert = TreeArtifactExpert(spec, regression, binary)
    prediction = expert.predict(
        ExpertInput(
            symbol="SPY",
            as_of=pd.Timestamp("2024-01-02"),
            horizon=5,
            history=pd.DataFrame(
                {"date": [pd.Timestamp("2024-01-02")], "volatility_20": [0.2]}
            ),
        )
    )
    assert prediction.expected_return == 0.012
    assert prediction.probability_up == 0.7
    assert prediction.predicted_std == pytest.approx(0.04)
