"""Leakage-safe financial features and prediction labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


IDENTIFIER_COLUMNS = ["date", "symbol"]
RAW_MARKET_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    rolling = series.rolling(window=window, min_periods=window)
    return _safe_divide(series - rolling.mean(), rolling.std(ddof=0))


def _add_trend_features(frame: pd.DataFrame, log_price: pd.Series, window: int) -> None:
    # A global integer time index is valid here: rolling slope/correlation are
    # invariant to an additive shift of x inside each window.
    x = pd.Series(np.arange(len(frame), dtype=float), index=frame.index)
    rolling_x = x.rolling(window=window, min_periods=window)
    covariance = log_price.rolling(window=window, min_periods=window).cov(x)
    slope = _safe_divide(covariance, rolling_x.var())
    correlation = log_price.rolling(window=window, min_periods=window).corr(x)
    frame[f"trend_slope_ann_{window}"] = slope * 252.0
    frame[f"trend_r2_{window}"] = correlation.pow(2).clip(0.0, 1.0)


def _asset_features(group: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    frame = group.sort_values("date").copy()
    feature_config = config["features"]
    annualization = float(feature_config["annualization"])
    sqrt_annualization = np.sqrt(annualization)

    # Adjust OHLC with the same factor as close. This prevents split artefacts in
    # overnight/gap features while preserving intraday ratios.
    adjustment_factor = _safe_divide(frame["adj_close"], frame["close"])
    adjusted_open = frame["open"] * adjustment_factor
    adjusted_high = frame["high"] * adjustment_factor
    adjusted_low = frame["low"] * adjustment_factor
    log_price = np.log(frame["adj_close"].where(frame["adj_close"] > 0.0))

    frame["asset_age_days"] = (frame["date"] - frame["date"].iloc[0]).dt.days
    frame["log_price"] = log_price
    frame["log_volume"] = np.log1p(frame["volume"].clip(lower=0.0))
    frame["log_dollar_volume"] = np.log1p(
        (frame["close"].clip(lower=0.0) * frame["volume"].clip(lower=0.0))
    )

    for window in feature_config["return_windows"]:
        window = int(window)
        frame[f"return_{window}"] = frame["adj_close"].pct_change(window, fill_method=None)
        frame[f"log_return_{window}"] = log_price.diff(window)
        frame[f"momentum_{window}"] = frame[f"return_{window}"]

    previous_adjusted_close = frame["adj_close"].shift(1)
    frame["overnight_return_1"] = _safe_divide(adjusted_open, previous_adjusted_close) - 1.0
    frame["intraday_return_1"] = _safe_divide(frame["close"], frame["open"]) - 1.0
    frame["high_low_range"] = np.log(_safe_divide(frame["high"], frame["low"]))
    frame["close_location"] = _safe_divide(
        frame["close"] - frame["low"], frame["high"] - frame["low"]
    )

    true_range = pd.concat(
        [
            adjusted_high - adjusted_low,
            (adjusted_high - previous_adjusted_close).abs(),
            (adjusted_low - previous_adjusted_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_window = int(feature_config["atr_window"])
    frame[f"atr_normalized_{atr_window}"] = _safe_divide(
        true_range.rolling(atr_window, min_periods=atr_window).mean(), frame["adj_close"]
    )

    rsi_window = int(feature_config["rsi_window"])
    price_delta = frame["adj_close"].diff()
    average_gain = price_delta.clip(lower=0.0).ewm(
        alpha=1.0 / rsi_window, adjust=False, min_periods=rsi_window
    ).mean()
    average_loss = (-price_delta.clip(upper=0.0)).ewm(
        alpha=1.0 / rsi_window, adjust=False, min_periods=rsi_window
    ).mean()
    relative_strength = _safe_divide(average_gain, average_loss)
    frame[f"rsi_{rsi_window}"] = 100.0 - (100.0 / (1.0 + relative_strength))

    daily_return = frame["log_return_1"]
    downside_squared = daily_return.clip(upper=0.0).pow(2)
    parkinson_term = np.log(_safe_divide(frame["high"], frame["low"])).pow(2)
    for window in feature_config["rolling_windows"]:
        window = int(window)
        rolling_return = daily_return.rolling(window=window, min_periods=window)
        frame[f"volatility_{window}"] = rolling_return.std(ddof=1) * sqrt_annualization
        frame[f"downside_volatility_{window}"] = np.sqrt(
            downside_squared.rolling(window, min_periods=window).mean() * annualization
        )
        frame[f"parkinson_volatility_{window}"] = np.sqrt(
            parkinson_term.rolling(window, min_periods=window).mean()
            * annualization
            / (4.0 * np.log(2.0))
        )
        frame[f"return_skew_{window}"] = rolling_return.skew()
        frame[f"return_kurtosis_{window}"] = rolling_return.kurt()
        frame[f"autocorrelation_1_{window}"] = rolling_return.corr(daily_return.shift(1))
        frame[f"historical_var_05_{window}"] = rolling_return.quantile(0.05)
        frame[f"drawdown_from_peak_{window}"] = (
            _safe_divide(frame["adj_close"], frame["adj_close"].rolling(window).max()) - 1.0
        )
        frame[f"volume_zscore_{window}"] = _rolling_zscore(frame["log_volume"], window)
        frame[f"dollar_volume_zscore_{window}"] = _rolling_zscore(
            frame["log_dollar_volume"], window
        )
        amihud = _safe_divide(
            daily_return.abs(), frame["close"] * frame["volume"]
        )
        frame[f"amihud_log_{window}"] = np.log1p(
            1e9 * amihud.rolling(window, min_periods=window).mean()
        )

    frame["volume_log_change_1"] = frame["log_volume"].diff()
    for span in feature_config["ema_spans"]:
        span = int(span)
        ema = frame["adj_close"].ewm(span=span, adjust=False, min_periods=span).mean()
        frame[f"price_to_ema_{span}"] = _safe_divide(frame["adj_close"], ema) - 1.0

    for window in feature_config["trend_windows"]:
        _add_trend_features(frame, log_price, int(window))

    day_of_week = frame["date"].dt.dayofweek.astype(float)
    month = frame["date"].dt.month.astype(float) - 1.0
    frame["day_of_week_sin"] = np.sin(2.0 * np.pi * day_of_week / 5.0)
    frame["day_of_week_cos"] = np.cos(2.0 * np.pi * day_of_week / 5.0)
    frame["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    frame["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    return frame


def add_asset_features(panel: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    frames = [_asset_features(group, config) for _, group in panel.groupby("symbol", sort=False)]
    return pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)


def add_cross_asset_features(panel: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    frame = panel.copy()
    context_columns = [
        "log_return_1",
        "momentum_5",
        "momentum_20",
        "volatility_20",
        "drawdown_from_peak_60",
    ]
    available_context = [column for column in context_columns if column in frame.columns]
    spy = frame.loc[frame["symbol"].eq("SPY"), ["date", *available_context]].copy()
    if not spy.empty:
        spy = spy.rename(columns={column: f"spy_{column}" for column in available_context})
        frame = frame.merge(spy, on="date", how="left", validate="many_to_one")

        beta_window = int(config["features"]["beta_window"])
        grouped_frames: list[pd.DataFrame] = []
        for _, group in frame.groupby("symbol", sort=False):
            group = group.sort_values("date").copy()
            market_return = group["spy_log_return_1"]
            covariance = group["log_return_1"].rolling(beta_window).cov(market_return)
            market_variance = market_return.rolling(beta_window).var()
            group[f"beta_spy_{beta_window}"] = _safe_divide(covariance, market_variance)
            group[f"correlation_spy_{beta_window}"] = group["log_return_1"].rolling(
                beta_window
            ).corr(market_return)
            if "momentum_20" in group and "spy_momentum_20" in group:
                group["relative_momentum_spy_20"] = (
                    group["momentum_20"] - group["spy_momentum_20"]
                )
            grouped_frames.append(group)
        frame = pd.concat(grouped_frames, ignore_index=True)

    rank_columns = [
        column
        for column in config["features"]["cross_sectional_columns"]
        if column in frame.columns
    ]
    for column in rank_columns:
        frame[f"cross_section_rank_{column}"] = frame.groupby("date")[column].rank(
            pct=True, method="average"
        )
    frame["cross_section_breadth_up"] = frame.groupby("date")["return_1"].transform(
        lambda values: values.gt(0.0).mean()
    )
    frame["cross_section_return_dispersion"] = frame.groupby("date")["log_return_1"].transform(
        "std"
    )
    frame["cross_section_asset_count"] = frame.groupby("date")["symbol"].transform("count")
    return frame.sort_values(["date", "symbol"]).reset_index(drop=True)


def add_macro_derived_features(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    macro_columns = sorted(
        column
        for column in frame.columns
        if column.startswith("macro_") and not column.endswith("_age_days")
    )
    if not macro_columns:
        return frame

    daily = frame[["date", *macro_columns]].drop_duplicates("date").sort_values("date")
    for column in macro_columns:
        daily[f"{column}_change_1"] = daily[column].diff(1)
        daily[f"{column}_change_5"] = daily[column].diff(5)
        daily[f"{column}_zscore_60"] = _rolling_zscore(daily[column], 60)

    if {"macro_dgs10", "macro_dgs2"}.issubset(daily.columns):
        daily["macro_curve_10y_2y_computed"] = daily["macro_dgs10"] - daily["macro_dgs2"]
    derived = [column for column in daily.columns if column not in {"date", *macro_columns}]
    return frame.merge(daily[["date", *derived]], on="date", how="left", validate="many_to_one")


def add_prediction_labels(panel: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add close-to-close diagnostics and executable next-open prediction labels."""
    frames: list[pd.DataFrame] = []
    cost_buffer = float(config["labels"]["cost_buffer_bps"]) / 10_000.0
    for _, group in panel.groupby("symbol", sort=False):
        group = group.sort_values("date").copy()
        adjustment_factor = _safe_divide(group["adj_close"], group["close"])
        adjusted_open = group["open"] * adjustment_factor
        next_open = adjusted_open.shift(-1)
        for horizon in config["labels"]["horizons"]:
            horizon = int(horizon)
            future_close = group["adj_close"].shift(-horizon)
            executable_log_return = np.log(_safe_divide(future_close, next_open))
            close_to_close_log_return = np.log(
                _safe_divide(future_close, group["adj_close"])
            )
            group[f"target_return_{horizon}"] = executable_log_return
            group[f"target_close_to_close_return_{horizon}"] = close_to_close_log_return

            valid = executable_log_return.notna()
            up = pd.Series(pd.NA, index=group.index, dtype="Int8")
            up.loc[valid] = executable_log_return.loc[valid].gt(cost_buffer).astype("int8")
            group[f"target_up_{horizon}"] = up

            trade_class = pd.Series(pd.NA, index=group.index, dtype="Int8")
            trade_class.loc[valid] = 0
            trade_class.loc[valid & executable_log_return.gt(cost_buffer)] = 1
            trade_class.loc[valid & executable_log_return.lt(-cost_buffer)] = -1
            group[f"target_trade_class_{horizon}"] = trade_class
        frames.append(group)
    return pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)


def sanitize_numeric_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    result[numeric_columns] = result[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return result
