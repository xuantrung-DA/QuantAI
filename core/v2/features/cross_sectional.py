"""Cross-sectional transforms that never mix information across decision dates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _groups(date_column: str, within: str | Sequence[str] | None) -> list[str]:
    if within is None:
        return [date_column]
    values = [within] if isinstance(within, str) else list(within)
    return [date_column, *values]


def percentile_rank(
    frame: pd.DataFrame,
    value_column: str,
    *,
    date_column: str = "timestamp",
    within: str | Sequence[str] | None = None,
    output_column: str | None = None,
) -> pd.Series:
    required = set(_groups(date_column, within) + [value_column])
    if missing := sorted(required - set(frame.columns)):
        raise KeyError(f"Cross-sectional columns missing: {missing}")
    result = frame.groupby(_groups(date_column, within), dropna=False)[value_column].rank(
        method="average", pct=True
    )
    result.name = output_column or f"{value_column}_rank"
    return result


def winsorized_zscore(
    frame: pd.DataFrame,
    value_column: str,
    *,
    date_column: str = "timestamp",
    within: str | Sequence[str] | None = None,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
    output_column: str | None = None,
) -> pd.Series:
    if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
        raise ValueError("Winsorization quantiles are invalid")
    groups = _groups(date_column, within)
    required = set(groups + [value_column])
    if missing := sorted(required - set(frame.columns)):
        raise KeyError(f"Cross-sectional columns missing: {missing}")
    values = pd.to_numeric(frame[value_column], errors="coerce")
    grouped = values.groupby([frame[column] for column in groups], dropna=False)
    lower = grouped.transform(lambda series: series.quantile(lower_quantile))
    upper = grouped.transform(lambda series: series.quantile(upper_quantile))
    clipped = values.clip(lower=lower, upper=upper)
    clipped_group = clipped.groupby([frame[column] for column in groups], dropna=False)
    mean = clipped_group.transform("mean")
    standard_deviation = clipped_group.transform(lambda series: series.std(ddof=0))
    result = (clipped - mean) / standard_deviation.replace(0.0, np.nan)
    result = result.where(standard_deviation.ne(0.0), 0.0)
    result.name = output_column or f"{value_column}_zscore"
    return result
