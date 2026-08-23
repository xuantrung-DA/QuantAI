import numpy as np
import pandas as pd

from core.v2.features.cross_sectional import percentile_rank, winsorized_zscore
from core.v2.targets import build_v2_targets, causal_rolling_beta, execution_aligned_returns


def _price_panel(periods: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=periods)
    records = []
    parameters = {
        "AAA": (0.0010, 0.006),
        "BBB": (0.0007, 0.008),
        "CCC": (0.0003, 0.010),
        "SPY": (0.0005, 0.005),
    }
    for asset, (drift, amplitude) in parameters.items():
        index = np.arange(periods, dtype=float)
        close = 100.0 * np.exp(np.cumsum(drift + amplitude * np.sin(index / 8.0)))
        for date, price in zip(dates, close, strict=True):
            records.append(
                {
                    "timestamp": date,
                    "asset_id": asset,
                    "open": price * 0.999,
                    "close": price,
                    "closeadj": price,
                }
            )
    return pd.DataFrame(records)


def _metadata(prices: pd.DataFrame) -> pd.DataFrame:
    sectors = {"AAA": "technology", "BBB": "technology", "CCC": "technology", "SPY": "market"}
    result = prices[["timestamp", "asset_id"]].copy()
    result["sector"] = result["asset_id"].map(sectors)
    return result


def test_execution_target_uses_open_t1_and_close_th() -> None:
    prices = _price_panel(40)
    result = execution_aligned_returns(prices, horizons=(20,))
    asset = prices.loc[prices["asset_id"].eq("AAA")].reset_index(drop=True)
    expected = np.log(asset.loc[20, "closeadj"] / asset.loc[1, "open"])
    actual = result.loc[result["asset_id"].eq("AAA"), "target_raw_h20"].iloc[0]
    assert np.isclose(actual, expected)


def test_v2_targets_obey_market_sector_and_rank_identities() -> None:
    prices = _price_panel()
    result = build_v2_targets(
        prices,
        _metadata(prices),
        horizons=(20,),
        beta_window=20,
        minimum_beta_observations=10,
        minimum_sector_assets=3,
    )
    valid = result.loc[
        result["asset_id"].eq("AAA")
        & result["target_sector_relative_h20"].notna()
        & result["rolling_beta"].notna()
    ].iloc[0]
    assert np.isclose(
        valid["target_market_adjusted_h20"],
        valid["target_raw_h20"] - valid["market_return_h20"],
    )
    assert np.isclose(
        valid["target_beta_residual_h20"],
        valid["target_raw_h20"] - valid["rolling_beta"] * valid["market_return_h20"],
    )
    assert 0.0 < valid["target_rank_h20"] <= 1.0
    assert result.loc[result["asset_id"].eq("SPY"), "target_rank_h20"].isna().all()


def test_rolling_beta_is_unchanged_by_future_price_mutation() -> None:
    prices = _price_panel()
    cutoff = pd.Timestamp("2023-03-31")
    original = causal_rolling_beta(
        prices,
        benchmark_asset="SPY",
        window=20,
        minimum_observations=10,
    )
    changed = prices.copy()
    changed.loc[changed["timestamp"] > cutoff, "closeadj"] *= 100.0
    altered = causal_rolling_beta(
        changed,
        benchmark_asset="SPY",
        window=20,
        minimum_observations=10,
    )
    left = original.loc[original["timestamp"] <= cutoff, "rolling_beta"].to_numpy()
    right = altered.loc[altered["timestamp"] <= cutoff, "rolling_beta"].to_numpy()
    np.testing.assert_allclose(left, right, equal_nan=True)


def test_cross_sectional_transforms_are_date_local() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-02"] * 3 + ["2024-01-03"] * 3),
            "asset_id": ["A", "B", "C"] * 2,
            "signal": [1.0, 2.0, 100.0, 2.0, 3.0, 4.0],
        }
    )
    original_rank = percentile_rank(frame, "signal")
    original_z = winsorized_zscore(frame, "signal", lower_quantile=0.0, upper_quantile=1.0)
    changed = frame.copy()
    changed.loc[changed["timestamp"].eq(pd.Timestamp("2024-01-03")), "signal"] *= 1000.0
    changed_rank = percentile_rank(changed, "signal")
    changed_z = winsorized_zscore(changed, "signal", lower_quantile=0.0, upper_quantile=1.0)
    first_date = frame["timestamp"].eq(pd.Timestamp("2024-01-02"))
    np.testing.assert_allclose(original_rank[first_date], changed_rank[first_date])
    np.testing.assert_allclose(original_z[first_date], changed_z[first_date])
