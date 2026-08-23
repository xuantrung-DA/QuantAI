from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import DEFAULT_CONFIG
from core.datasets import PanelSequenceDataset, TrainOnlyStandardizer
from core.features import add_asset_features, add_prediction_labels


def _market_frame(rows: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=rows)
    close = pd.Series(np.linspace(100.0, 130.0, rows))
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": "TEST",
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "adj_close": close,
            "volume": np.linspace(1_000_000, 1_500_000, rows),
        }
    )


def test_asset_features_are_causal() -> None:
    config = DEFAULT_CONFIG
    original = _market_frame()
    changed = original.copy()
    changed.loc[changed.index[-1], ["open", "high", "low", "close", "adj_close"]] *= 2.0

    original_features = add_asset_features(original, config)
    changed_features = add_asset_features(changed, config)
    columns = ["return_5", "volatility_20", "rsi_14", "trend_r2_20"]
    pd.testing.assert_frame_equal(
        original_features.loc[:-2, columns],
        changed_features.loc[:-2, columns],
        check_exact=False,
    )


def test_execution_label_starts_at_next_open() -> None:
    frame = _market_frame(30)
    config = {
        **DEFAULT_CONFIG,
        "labels": {"horizons": [1, 5], "cost_buffer_bps": 0.0},
    }
    labeled = add_prediction_labels(frame, config)
    expected_one_day = np.log(frame.loc[1, "adj_close"] / frame.loc[1, "open"])
    expected_five_day = np.log(frame.loc[5, "adj_close"] / frame.loc[1, "open"])
    assert np.isclose(labeled.loc[0, "target_return_1"], expected_one_day)
    assert np.isclose(labeled.loc[0, "target_return_5"], expected_five_day)
    assert pd.isna(labeled.loc[len(labeled) - 1, "target_return_1"])


def test_standardizer_is_train_only_and_nan_aware() -> None:
    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "b": [5.0, 5.0, 5.0, 5.0]})
    future = pd.DataFrame({"a": [100.0], "b": [5.0]})
    scaler = TrainOnlyStandardizer().fit(train, ["a", "b"])
    transformed = scaler.transform(future)
    assert transformed.loc[0, "a"] > 10.0 - 1e-6  # clipped using train statistics
    assert transformed.loc[0, "b"] == 0.0


def test_sequence_dataset_returns_masked_causal_windows() -> None:
    panel = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=8),
            "symbol": "TEST",
            "feature_a": [np.nan, 1, 2, 3, 4, 5, 6, 7],
            "feature_b": [np.nan] * 8,
            "target_return_1": np.arange(8, dtype=float),
        }
    )
    dataset = PanelSequenceDataset(
        panel, ["feature_a", "feature_b"], "target_return_1", sequence_length=4
    )
    sample = dataset[0]
    assert sample["x"].shape == (4, 2)
    assert sample["mask"].shape == (4, 2)
    assert sample["mask"][:, 1].sum().item() == 0
    assert sample["date"].startswith("2024-01-04")
