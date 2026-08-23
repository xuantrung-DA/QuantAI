import pandas as pd
import pytest

from core.v2.data.availability import (
    attach_conservative_availability,
    next_trading_session,
    point_in_time_join,
)


def test_date_only_release_waits_until_next_session() -> None:
    sessions = pd.to_datetime(["2024-04-25", "2024-04-26", "2024-04-29"])
    assert next_trading_session("2024-04-26", sessions) == pd.Timestamp("2024-04-29")


def test_conservative_availability_is_strictly_after_filing_date() -> None:
    facts = pd.DataFrame({"asset_id": [1], "filing_date": ["2024-04-26"]})
    result = attach_conservative_availability(
        facts,
        release_column="filing_date",
        trading_sessions=["2024-04-26", "2024-04-29"],
    )
    assert result.loc[0, "available_from"] == pd.Timestamp("2024-04-29")


def test_point_in_time_join_never_exposes_future_filing() -> None:
    decisions = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-04-26", "2024-04-29", "2024-07-30"]),
            "asset_id": [1, 1, 1],
        }
    )
    facts = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "available_from": pd.to_datetime(["2024-04-29", "2024-07-30"]),
            "reported_eps": [1.0, 1.2],
        }
    )
    joined = point_in_time_join(decisions, facts, by="asset_id")
    assert pd.isna(joined.loc[0, "reported_eps"])
    assert joined.loc[1, "reported_eps"] == 1.0
    assert joined.loc[2, "reported_eps"] == 1.2
    visible = joined["available_from"].notna()
    assert (
        joined.loc[visible, "available_from"] <= joined.loc[visible, "timestamp"]
    ).all()


def test_point_in_time_join_rejects_duplicate_availability() -> None:
    decisions = pd.DataFrame({"timestamp": ["2024-05-01"], "asset_id": [1]})
    facts = pd.DataFrame(
        {
            "asset_id": [1, 1],
            "available_from": ["2024-04-29", "2024-04-29"],
            "reported_eps": [1.0, 999.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        point_in_time_join(decisions, facts, by="asset_id")

