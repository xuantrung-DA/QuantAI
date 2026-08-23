"""Causal feature estimates that remain usable with short listing histories."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from core.router.cold_start_config import ColdStartFeatureSpec, ColdStartSettings
from core.router.cold_start_types import FeatureObservation, LocalFeatureEstimate


class ColdStartFeatureExtractor:
    def __init__(self, raw_market: pd.DataFrame, settings: ColdStartSettings) -> None:
        required = {"date", "symbol", "close", "adj_close", "volume"}
        missing = required.difference(raw_market.columns)
        if missing:
            raise KeyError(f"Raw market panel is missing columns: {sorted(missing)}")
        frame = raw_market.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        if frame.duplicated(["date", "symbol"]).any():
            raise ValueError("Raw market panel contains duplicate date/symbol keys")
        self.raw_market = frame.sort_values(["symbol", "date"]).reset_index(drop=True)
        self.settings = settings

    def history(
        self, symbol: str, as_of: pd.Timestamp, visible_days: int | None
    ) -> pd.DataFrame:
        history = self.raw_market.loc[
            self.raw_market["symbol"].eq(symbol.upper())
            & self.raw_market["date"].le(as_of)
        ].sort_values("date")
        if visible_days is not None:
            if visible_days < 0:
                raise ValueError("visible_days must be non-negative")
            history = history.tail(visible_days)
        return history.copy().reset_index(drop=True)

    @staticmethod
    def _value_if_ready(value: float, n_eff: int, spec: ColdStartFeatureSpec) -> float | None:
        if n_eff < spec.minimum_observations or not math.isfinite(value):
            return None
        return float(value)

    @lru_cache(maxsize=256)
    def _benchmark_returns(self, benchmark: str, as_of: pd.Timestamp) -> pd.DataFrame:
        history = self.history(benchmark, as_of, visible_days=None)
        result = history[["date", "adj_close"]].copy()
        result["benchmark_return"] = np.log(result["adj_close"]).diff()
        return result[["date", "benchmark_return"]].dropna()

    def extract(
        self,
        symbol: str,
        as_of: pd.Timestamp,
        visible_days: int | None,
        benchmark: str | None = None,
    ) -> LocalFeatureEstimate:
        symbol = symbol.upper()
        benchmark = (benchmark or self.settings.benchmark).upper()
        history = self.history(symbol, as_of, visible_days)
        if history.empty:
            return LocalFeatureEstimate(
                symbol=symbol,
                as_of=as_of,
                history_days=0,
                first_visible_date=None,
                observations=tuple(
                    FeatureObservation(spec.name, None, 0) for spec in self.settings.features
                ),
            )

        log_price = np.log(history["adj_close"].where(history["adj_close"] > 0.0))
        returns = log_price.diff().dropna()
        dollar_volume = history["close"].clip(lower=0.0) * history["volume"].clip(lower=0.0)
        benchmark_returns = self._benchmark_returns(benchmark, as_of)
        target_returns = pd.DataFrame(
            {"date": history["date"].iloc[1:].to_numpy(), "target_return": returns.to_numpy()}
        )
        paired = target_returns.merge(benchmark_returns, on="date", how="inner")

        observations: list[FeatureObservation] = []
        for spec in self.settings.features:
            value: float | None = None
            n_eff = 0
            if spec.name.startswith("volatility_"):
                sample = returns.tail(spec.window)
                n_eff = len(sample)
                raw = float(sample.std(ddof=1) * np.sqrt(252.0)) if n_eff >= 2 else np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name == "trend_slope_ann_20" or spec.name == "trend_r2_20":
                sample = log_price.tail(spec.window).dropna()
                n_eff = len(sample)
                if n_eff >= 2:
                    x = np.arange(n_eff, dtype=float)
                    slope = float(np.polyfit(x, sample.to_numpy(), 1)[0] * 252.0)
                    correlation = float(np.corrcoef(x, sample.to_numpy())[0, 1])
                    raw = slope if spec.name == "trend_slope_ann_20" else correlation**2
                else:
                    raw = np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name == "momentum_20":
                sample = history["adj_close"].tail(spec.window)
                n_eff = len(sample)
                raw = float(sample.iloc[-1] / sample.iloc[0] - 1.0) if n_eff >= 2 else np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name == "liquidity_log_dollar_volume_20":
                sample = np.log1p(dollar_volume.tail(spec.window))
                n_eff = len(sample)
                raw = float(sample.median()) if n_eff else np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name == "amihud_log_20":
                aligned_volume = dollar_volume.iloc[1:]
                amihud = returns.abs().to_numpy() / aligned_volume.replace(0.0, np.nan).to_numpy()
                sample = pd.Series(amihud).replace([np.inf, -np.inf], np.nan).dropna().tail(
                    spec.window
                )
                n_eff = len(sample)
                raw = float(np.log1p(1e9 * sample.mean())) if n_eff else np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name in {"beta_spy_60", "correlation_spy_60"}:
                sample = paired.tail(spec.window).dropna()
                n_eff = len(sample)
                if n_eff >= 2:
                    benchmark_variance = float(sample["benchmark_return"].var(ddof=1))
                    covariance = float(
                        sample[["target_return", "benchmark_return"]].cov().iloc[0, 1]
                    )
                    beta = covariance / benchmark_variance if benchmark_variance > 0.0 else np.nan
                    correlation = float(
                        sample["target_return"].corr(sample["benchmark_return"])
                    )
                    raw = beta if spec.name == "beta_spy_60" else correlation
                else:
                    raw = np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            elif spec.name == "autocorrelation_1_60":
                sample = returns.tail(spec.window)
                n_eff = max(len(sample) - 1, 0)
                raw = float(sample.autocorr(1)) if len(sample) >= 3 else np.nan
                value = self._value_if_ready(raw, n_eff, spec)
            else:
                raise KeyError(f"Unsupported cold-start feature: {spec.name}")
            observations.append(FeatureObservation(spec.name, value, n_eff))

        return LocalFeatureEstimate(
            symbol=symbol,
            as_of=as_of,
            history_days=len(history),
            first_visible_date=pd.Timestamp(history["date"].iloc[0]),
            observations=tuple(observations),
        )
