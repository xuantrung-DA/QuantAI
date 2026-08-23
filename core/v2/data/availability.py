"""Conservative availability timestamps and leakage-safe as-of joins."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd


def next_trading_session(
    released_at: object,
    trading_sessions: Iterable[object],
) -> pd.Timestamp:
    """Return the first session strictly after a date-only release timestamp.

    V2 assumes a source that only supplies a filing date may have arrived after
    the market close. It therefore becomes usable on the next trading session.
    """
    release = pd.Timestamp(released_at)
    sessions = pd.DatetimeIndex(pd.to_datetime(list(trading_sessions), errors="raise"))
    sessions = sessions.sort_values().unique()
    eligible = sessions[sessions.normalize() > release.normalize()]
    if len(eligible) == 0:
        raise ValueError("No trading session exists after the release timestamp")
    return pd.Timestamp(eligible[0])


def attach_conservative_availability(
    facts: pd.DataFrame,
    *,
    release_column: str,
    trading_sessions: Iterable[object],
    output_column: str = "available_from",
) -> pd.DataFrame:
    if release_column not in facts:
        raise KeyError(release_column)
    result = facts.copy()
    result[output_column] = [
        next_trading_session(value, trading_sessions)
        for value in result[release_column]
    ]
    return result


def point_in_time_join(
    decisions: pd.DataFrame,
    facts: pd.DataFrame,
    *,
    by: str | Sequence[str],
    decision_column: str = "timestamp",
    availability_column: str = "available_from",
) -> pd.DataFrame:
    """Backward as-of join that rejects duplicate or future-visible facts."""
    keys = [by] if isinstance(by, str) else list(by)
    required_decisions = set(keys + [decision_column])
    required_facts = set(keys + [availability_column])
    if missing := sorted(required_decisions - set(decisions.columns)):
        raise KeyError(f"Decision columns missing: {missing}")
    if missing := sorted(required_facts - set(facts.columns)):
        raise KeyError(f"Fact columns missing: {missing}")

    left = decisions.copy()
    right = facts.copy()
    left[decision_column] = pd.to_datetime(left[decision_column], errors="raise")
    right[availability_column] = pd.to_datetime(
        right[availability_column], errors="raise"
    )
    if right.duplicated(keys + [availability_column]).any():
        raise ValueError("Facts contain duplicate entity/availability observations")

    # pandas merge_asof requires global ordering on the timestamp key.
    left = left.sort_values([decision_column, *keys]).reset_index(drop=True)
    right = right.sort_values([availability_column, *keys]).reset_index(drop=True)
    joined = pd.merge_asof(
        left,
        right,
        left_on=decision_column,
        right_on=availability_column,
        by=keys,
        direction="backward",
        allow_exact_matches=True,
        suffixes=("", "_fact"),
    )
    visible = joined[availability_column].notna()
    if (
        joined.loc[visible, availability_column]
        > joined.loc[visible, decision_column]
    ).any():
        raise AssertionError("Future fact crossed the point-in-time join boundary")
    return joined

