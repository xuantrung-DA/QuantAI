"""Causal feature access used by routing and selected-expert inference."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from core.router.types import DataAvailability, PredictionQuery


@runtime_checkable
class FeatureProvider(Protocol):
    def describe(self, query: PredictionQuery) -> DataAvailability: ...

    def get_view(
        self,
        query: PredictionQuery,
        required_features: Sequence[str],
        lookback: int,
    ) -> pd.DataFrame: ...


class PanelFeatureProvider:
    """Read-only, as-of-safe access to a long date/symbol feature panel."""

    def __init__(
        self,
        panel: pd.DataFrame,
        quality_features: Sequence[str] | None = None,
    ) -> None:
        required = {"date", "symbol"}
        missing = required.difference(panel.columns)
        if missing:
            raise KeyError(f"Feature panel is missing columns: {sorted(missing)}")
        data = panel.copy()
        data["date"] = pd.to_datetime(data["date"])
        if data["date"].isna().any():
            raise ValueError("Feature panel contains invalid dates")
        if data.duplicated(["date", "symbol"]).any():
            raise ValueError("Feature panel contains duplicate date/symbol keys")
        self._panel = data.sort_values(["symbol", "date"]).reset_index(drop=True)
        if quality_features is None:
            quality_features = [
                column
                for column in data.select_dtypes(include=[np.number]).columns
                if not column.startswith("target_")
            ]
        unknown = set(quality_features).difference(data.columns)
        if unknown:
            raise KeyError(f"Unknown quality features: {sorted(unknown)}")
        self._quality_features = tuple(quality_features)
        self._available_features = frozenset(data.columns).difference({"date", "symbol"})

    def _history(self, query: PredictionQuery) -> pd.DataFrame:
        return self._panel.loc[
            self._panel["symbol"].eq(query.symbol)
            & self._panel["date"].le(query.as_of)
        ]

    def describe(self, query: PredictionQuery) -> DataAvailability:
        history = self._history(query)
        if history.empty:
            return DataAvailability(
                symbol=query.symbol,
                as_of=query.as_of,
                history_days=0,
                available_features=self._available_features,
                data_quality=0.0,
                first_observation=None,
                last_observation=None,
            )
        if self._quality_features:
            latest = history.iloc[-1][list(self._quality_features)]
            quality = float(pd.to_numeric(latest, errors="coerce").notna().mean())
        else:
            quality = 1.0
        return DataAvailability(
            symbol=query.symbol,
            as_of=query.as_of,
            history_days=int(len(history)),
            available_features=self._available_features,
            data_quality=quality,
            first_observation=pd.Timestamp(history["date"].iloc[0]),
            last_observation=pd.Timestamp(history["date"].iloc[-1]),
        )

    def get_view(
        self,
        query: PredictionQuery,
        required_features: Sequence[str],
        lookback: int,
    ) -> pd.DataFrame:
        if lookback < 1:
            raise ValueError("lookback must be positive")
        missing = set(required_features).difference(self._panel.columns)
        if missing:
            raise KeyError(f"Required features are not present: {sorted(missing)}")
        history = self._history(query)
        if len(history) < lookback:
            raise ValueError(
                f"Only {len(history)} observations are available; {lookback} required"
            )
        columns = ["date", *required_features]
        view = history.loc[:, columns].tail(lookback).copy().reset_index(drop=True)
        if view["date"].max() > query.as_of:
            raise RuntimeError("Causal feature view contains data after as_of")
        return view
