"""Transparent causal h20/h60 relative-return targets for QuantAI V2."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def execution_aligned_returns(
    prices: pd.DataFrame,
    *,
    horizons: Iterable[int] = (20, 60),
    asset_column: str = "asset_id",
    date_column: str = "timestamp",
    open_column: str = "open",
    close_column: str = "close",
    adjusted_close_column: str = "closeadj",
) -> pd.DataFrame:
    """Return from total-return-adjusted open t+1 to adjusted close t+h."""
    required = {
        asset_column,
        date_column,
        open_column,
        close_column,
        adjusted_close_column,
    }
    if missing := sorted(required - set(prices.columns)):
        raise KeyError(f"Price columns missing: {missing}")
    values = tuple(sorted({int(horizon) for horizon in horizons}))
    if not values or values[0] < 1:
        raise ValueError("Horizons must contain positive trading-session counts")
    frame = prices.copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.sort_values([asset_column, date_column]).reset_index(drop=True)
    if frame.duplicated([asset_column, date_column]).any():
        raise ValueError("Price panel contains duplicate asset/date rows")
    numeric = frame[[open_column, close_column, adjusted_close_column]].apply(
        pd.to_numeric, errors="coerce"
    )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or (numeric <= 0).any().any():
        raise ValueError("Execution prices must be finite and strictly positive")

    adjustment_factor = numeric[adjusted_close_column] / numeric[close_column]
    frame["open_total_return_adj"] = numeric[open_column] * adjustment_factor
    grouped = frame.groupby(asset_column, sort=False)
    frame["entry_open_t1"] = grouped["open_total_return_adj"].shift(-1)
    for horizon in values:
        exit_column = f"exit_close_h{horizon}"
        target_column = f"target_raw_h{horizon}"
        frame[exit_column] = grouped[adjusted_close_column].shift(-horizon)
        frame[target_column] = np.log(frame[exit_column] / frame["entry_open_t1"])
    return frame


def causal_rolling_beta(
    prices: pd.DataFrame,
    *,
    benchmark_asset: str,
    window: int = 252,
    minimum_observations: int = 126,
    prior: float = 1.0,
    asset_column: str = "asset_id",
    date_column: str = "timestamp",
    adjusted_close_column: str = "closeadj",
) -> pd.DataFrame:
    """Estimate beta using returns observed no later than each decision date."""
    if not 2 <= minimum_observations <= window:
        raise ValueError("minimum_observations must be between 2 and window")
    required = {asset_column, date_column, adjusted_close_column}
    if missing := sorted(required - set(prices.columns)):
        raise KeyError(f"Beta columns missing: {missing}")
    frame = prices[[asset_column, date_column, adjusted_close_column]].copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.sort_values([asset_column, date_column])
    if frame.duplicated([asset_column, date_column]).any():
        raise ValueError("Beta input contains duplicate asset/date rows")
    frame["asset_return_1d"] = frame.groupby(asset_column, sort=False)[
        adjusted_close_column
    ].transform(lambda series: np.log(series.astype(float)).diff())
    wide = frame.pivot(index=date_column, columns=asset_column, values="asset_return_1d")
    if benchmark_asset not in wide:
        raise ValueError(f"Benchmark {benchmark_asset!r} is absent from the price panel")
    market = wide[benchmark_asset]
    market_variance = market.rolling(window, min_periods=minimum_observations).var()

    records: list[pd.DataFrame] = []
    for asset in wide.columns:
        series = wide[asset]
        valid = series.notna() & market.notna()
        observations = valid.astype(int).rolling(window, min_periods=1).sum()
        covariance = series.rolling(window, min_periods=minimum_observations).cov(market)
        raw_beta = covariance / market_variance.replace(0.0, np.nan)
        confidence = (observations / float(window)).clip(0.0, 1.0)
        beta = confidence * raw_beta + (1.0 - confidence) * prior
        beta = beta.where(observations >= minimum_observations)
        if asset == benchmark_asset:
            beta = beta.where(beta.isna(), 1.0)
        records.append(
            pd.DataFrame(
                {
                    date_column: wide.index,
                    asset_column: asset,
                    "rolling_beta": beta.to_numpy(),
                    "beta_observations": observations.to_numpy(dtype=int),
                }
            )
        )
    return pd.concat(records, ignore_index=True).sort_values(
        [asset_column, date_column]
    )


def add_relative_targets(
    target_frame: pd.DataFrame,
    *,
    horizons: Iterable[int],
    benchmark_asset: str,
    minimum_sector_assets: int = 5,
    asset_column: str = "asset_id",
    date_column: str = "timestamp",
    sector_column: str = "sector",
) -> pd.DataFrame:
    """Add market, beta, leave-one-out sector and date-local rank targets."""
    required = {asset_column, date_column, sector_column, "rolling_beta"}
    if missing := sorted(required - set(target_frame.columns)):
        raise KeyError(f"Relative-target columns missing: {missing}")
    if minimum_sector_assets < 2:
        raise ValueError("minimum_sector_assets must be at least two")
    frame = target_frame.copy()
    for horizon in sorted({int(value) for value in horizons}):
        raw = f"target_raw_h{horizon}"
        if raw not in frame:
            raise KeyError(raw)
        benchmark = (
            frame.loc[frame[asset_column].eq(benchmark_asset), [date_column, raw]]
            .drop_duplicates(date_column)
            .rename(columns={raw: f"market_return_h{horizon}"})
        )
        frame = frame.merge(benchmark, on=date_column, how="left", validate="many_to_one")
        market = f"market_return_h{horizon}"
        frame[f"target_market_adjusted_h{horizon}"] = frame[raw] - frame[market]
        frame[f"target_beta_residual_h{horizon}"] = (
            frame[raw] - frame["rolling_beta"] * frame[market]
        )

        group = frame.groupby([date_column, sector_column], dropna=False)[raw]
        total = group.transform("sum")
        count = group.transform("count")
        sector_return = (total - frame[raw]) / (count - 1)
        sector_return = sector_return.where(count >= minimum_sector_assets)
        frame[f"sector_return_loo_h{horizon}"] = sector_return
        relative = f"target_sector_relative_h{horizon}"
        rank = f"target_rank_h{horizon}"
        frame[relative] = frame[raw] - sector_return
        non_benchmark = frame[asset_column].ne(benchmark_asset)
        frame[rank] = (
            frame[relative]
            .where(non_benchmark)
            .groupby(frame[date_column])
            .rank(method="average", pct=True)
        )
    return frame


def build_v2_targets(
    prices: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    benchmark_asset: str = "SPY",
    horizons: Iterable[int] = (20, 60),
    beta_window: int = 252,
    minimum_beta_observations: int = 126,
    minimum_sector_assets: int = 5,
) -> pd.DataFrame:
    """Compose transparent V2 targets from prices and PIT sector metadata."""
    values = tuple(sorted({int(value) for value in horizons}))
    returns = execution_aligned_returns(prices, horizons=values)
    beta = causal_rolling_beta(
        prices,
        benchmark_asset=benchmark_asset,
        window=beta_window,
        minimum_observations=minimum_beta_observations,
    )
    required_metadata = {"timestamp", "asset_id", "sector"}
    if missing := sorted(required_metadata - set(metadata.columns)):
        raise KeyError(f"Metadata columns missing: {missing}")
    context = metadata[["timestamp", "asset_id", "sector"]].copy()
    context["timestamp"] = pd.to_datetime(context["timestamp"], errors="raise")
    if context.duplicated(["asset_id", "timestamp"]).any():
        raise ValueError("Metadata contains duplicate asset/date rows")
    combined = returns.merge(
        beta,
        on=["asset_id", "timestamp"],
        how="left",
        validate="one_to_one",
    ).merge(
        context,
        on=["asset_id", "timestamp"],
        how="left",
        validate="one_to_one",
    )
    return add_relative_targets(
        combined,
        horizons=values,
        benchmark_asset=benchmark_asset,
        minimum_sector_assets=minimum_sector_assets,
    )
