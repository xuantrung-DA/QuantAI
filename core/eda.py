"""Generate reproducible EDA tables, diagnostics, plots and an HTML report."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from core.config import load_config, resolve_path
from core.preprocess import load_market_panel


sns.set_theme(style="whitegrid", context="notebook")


def _maximum_drawdown(prices: pd.Series) -> float:
    wealth = prices / prices.iloc[0]
    return float((wealth / wealth.cummax() - 1.0).min())


def raw_data_quality(market: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for symbol, group in market.groupby("symbol", sort=True):
        group = group.sort_values("date")
        gaps = group["date"].diff().dt.days
        records.append(
            {
                "symbol": symbol,
                "rows": len(group),
                "start": group["date"].min().date().isoformat(),
                "end": group["date"].max().date().isoformat(),
                "duplicate_dates": int(group["date"].duplicated().sum()),
                "missing_cells": int(group.isna().sum().sum()),
                "zero_volume_rows": int(group["volume"].eq(0.0).sum()),
                "max_calendar_gap_days": int(gaps.max()) if gaps.notna().any() else 0,
            }
        )
    return pd.DataFrame(records)


def return_statistics(market: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for symbol, group in market.groupby("symbol", sort=True):
        prices = group.sort_values("date")["adj_close"]
        returns = np.log(prices).diff().dropna()
        records.append(
            {
                "symbol": symbol,
                "observations": len(returns),
                "annualized_log_return": float(returns.mean() * 252.0),
                "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(252.0)),
                "sharpe_zero_rate": float(
                    returns.mean() / returns.std(ddof=1) * np.sqrt(252.0)
                ),
                "skew": float(returns.skew()),
                "excess_kurtosis": float(returns.kurt()),
                "daily_var_05": float(returns.quantile(0.05)),
                "daily_cvar_05": float(returns.loc[returns <= returns.quantile(0.05)].mean()),
                "maximum_drawdown": _maximum_drawdown(prices),
                "autocorrelation_1": float(returns.autocorr(1)),
            }
        )
    return pd.DataFrame(records)


def time_series_diagnostics(market: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for symbol, group in market.groupby("symbol", sort=True):
        log_price = np.log(group.sort_values("date")["adj_close"]).dropna().tail(5000)
        returns = log_price.diff().dropna()
        squared_returns = returns.pow(2)
        record: dict[str, Any] = {"symbol": symbol, "observations": len(returns)}
        try:
            record["adf_log_price_pvalue"] = float(
                adfuller(log_price, maxlag=10, regression="c", autolag="BIC")[1]
            )
            record["adf_return_pvalue"] = float(
                adfuller(returns, maxlag=10, regression="c", autolag="BIC")[1]
            )
            record["ljung_box_return_lag10_pvalue"] = float(
                acorr_ljungbox(returns, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
            )
            record["ljung_box_squared_return_lag10_pvalue"] = float(
                acorr_ljungbox(squared_returns, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
            )
        except (ValueError, np.linalg.LinAlgError):
            record.update(
                {
                    "adf_log_price_pvalue": np.nan,
                    "adf_return_pvalue": np.nan,
                    "ljung_box_return_lag10_pvalue": np.nan,
                    "ljung_box_squared_return_lag10_pvalue": np.nan,
                }
            )
        records.append(record)
    return pd.DataFrame(records)


def feature_missingness(panel: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    missing = panel[feature_columns].isna().agg(["sum", "mean"]).T.reset_index()
    missing.columns = ["feature", "missing_rows", "missing_fraction"]
    missing["missing_rows"] = missing["missing_rows"].astype(int)
    return missing.sort_values(["missing_fraction", "feature"], ascending=[False, True])


def target_balance(panel: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for column in sorted(value for value in panel if value.startswith("target_up_")):
        valid = panel[column].dropna().astype(int)
        records.append(
            {
                "target": column,
                "valid_rows": len(valid),
                "positive_fraction": float(valid.mean()),
                "non_up_fraction": float(1.0 - valid.mean()),
            }
        )
    return pd.DataFrame(records)


def return_correlation(panel: pd.DataFrame, years: int) -> pd.DataFrame:
    cutoff = panel["date"].max() - pd.DateOffset(years=years)
    recent = panel.loc[panel["date"] >= cutoff]
    pivot = recent.pivot(index="date", columns="symbol", values="log_return_1")
    return pivot.corr(min_periods=60)


def _save_coverage_plot(quality: pd.DataFrame, output: Path) -> None:
    plot = quality.sort_values("start", ascending=False)
    start = pd.to_datetime(plot["start"])
    end = pd.to_datetime(plot["end"])
    origin = start.min()
    fig, axis = plt.subplots(figsize=(12, 8))
    axis.barh(plot["symbol"], (end - start).dt.days, left=(start - origin).dt.days)
    first_year = origin.year
    last_year = end.max().year
    tick_years = list(range(first_year, last_year + 1, 5))
    if tick_years[-1] != last_year:
        tick_years.append(last_year)
    tick_positions = [(pd.Timestamp(year=year, month=1, day=1) - origin).days for year in tick_years]
    axis.set_xticks(tick_positions, tick_years)
    axis.set_xlim(0, max((end.max() - origin).days, 1))
    axis.set_title("Raw market-data coverage")
    axis.set_xlabel("Year")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _save_price_plot(market: pd.DataFrame, symbols: list[str], output: Path) -> None:
    selected = market.loc[market["symbol"].isin(symbols)].copy()
    selected["normalized_price"] = selected.groupby("symbol")["adj_close"].transform(
        lambda values: values / values.iloc[0]
    )
    fig, axis = plt.subplots(figsize=(13, 7))
    sns.lineplot(data=selected, x="date", y="normalized_price", hue="symbol", ax=axis)
    axis.set_yscale("log")
    axis.set_title("Normalized adjusted prices (log scale)")
    axis.set_ylabel("Growth of 1.0")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _save_correlation_plot(correlation: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(13, 11))
    sns.heatmap(correlation, cmap="vlag", center=0.0, vmin=-1.0, vmax=1.0, ax=axis)
    axis.set_title("Daily return correlation — recent window")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _save_distribution_plot(panel: pd.DataFrame, symbols: list[str], output: Path) -> None:
    selected = panel.loc[panel["symbol"].isin(symbols), ["symbol", "log_return_1"]].dropna()
    lower, upper = selected["log_return_1"].quantile([0.005, 0.995])
    selected = selected.loc[selected["log_return_1"].between(lower, upper)]
    grid = sns.displot(
        selected,
        x="log_return_1",
        col="symbol",
        col_wrap=4,
        kind="hist",
        bins=60,
        facet_kws={"sharex": True, "sharey": False},
        height=3,
    )
    grid.figure.suptitle("Daily log-return distributions (0.5% tails clipped)", y=1.02)
    grid.figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(grid.figure)


def _save_missingness_plot(missing: pd.DataFrame, top_n: int, output: Path) -> None:
    nonzero = missing.loc[missing["missing_fraction"] > 0.0]
    plot = nonzero.head(top_n).sort_values("missing_fraction")
    fig, axis = plt.subplots(figsize=(11, max(5, len(plot) * 0.45)))
    axis.barh(plot["feature"], plot["missing_fraction"])
    axis.set_xlim(0.0, 1.0)
    axis.set_title("Features with non-zero missingness")
    axis.set_xlabel("Missing fraction")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _save_target_plot(balance: pd.DataFrame, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    sns.barplot(data=balance, x="target", y="positive_fraction", ax=axis)
    axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Cost-aware UP-label balance")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _html_table(frame: pd.DataFrame, rows: int = 30) -> str:
    return frame.head(rows).to_html(index=False, classes="dataframe", border=0, float_format="%.5f")


def _write_report(
    output: Path,
    summary: dict[str, Any],
    quality: pd.DataFrame,
    statistics: pd.DataFrame,
    diagnostics: pd.DataFrame,
    missing: pd.DataFrame,
    balance: pd.DataFrame,
) -> Path:
    report = output / "report.html"
    generated = html.escape(summary["generated_at_utc"])
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>QuantAI EDA</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 2rem auto; max-width: 1280px; color: #17202a; }}
h1, h2 {{ color: #12355b; }} .cards {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
.card {{ background: #edf5fb; padding: 1rem; border-radius: 8px; min-width: 150px; }}
img {{ max-width: 100%; border: 1px solid #ddd; margin: 0.5rem 0 1.5rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.85rem; }}
th, td {{ padding: 0.4rem; border-bottom: 1px solid #ddd; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.note {{ background: #fff4ce; padding: 1rem; border-left: 4px solid #d39e00; }}
</style></head><body>
<h1>QuantAI — Exploratory Data Analysis</h1><p>Generated {generated}</p>
<div class="cards"><div class="card"><b>{summary['raw_rows']:,}</b><br>raw rows</div>
<div class="card"><b>{summary['processed_rows']:,}</b><br>model rows</div>
<div class="card"><b>{summary['symbol_count']}</b><br>symbols</div>
<div class="card"><b>{summary['feature_count']}</b><br>numeric features</div></div>
<p class="note">Missing feature values are intentionally not globally imputed. Tree models can consume NaNs;
sequence models must fit their scaler/imputer on each training fold and retain the supplied missing mask.</p>
<h2>Coverage</h2><img src="coverage.png" alt="coverage"><h3>Raw data quality</h3>{_html_table(quality)}
<h2>Market behavior</h2><img src="normalized_prices.png" alt="normalized prices">
<img src="return_distributions.png" alt="return distributions">
<img src="return_correlation.png" alt="return correlation"><h3>Return statistics</h3>{_html_table(statistics)}
<h3>Time-series diagnostics</h3>{_html_table(diagnostics)}
<h2>Model readiness</h2><img src="feature_missingness.png" alt="feature missingness">
<h3>Feature missingness</h3>{_html_table(missing)}
<img src="target_balance.png" alt="target balance"><h3>Target balance</h3>{_html_table(balance)}
</body></html>"""
    report.write_text(body, encoding="utf-8")
    return report


def run(
    config_path: str | Path | None = None,
    panel_path: str | Path | None = None,
) -> Path:
    config = load_config(config_path)
    paths = config["resolved_paths"]
    output = resolve_path(paths["reports"])
    output.mkdir(parents=True, exist_ok=True)
    panel_file = resolve_path(panel_path or Path(paths["processed"]) / "model_panel.parquet")
    manifest_file = panel_file.parent / "feature_manifest.json"
    if not panel_file.exists() or not manifest_file.exists():
        raise FileNotFoundError("Run core.preprocess before generating processed-data EDA")

    market = load_market_panel(paths["raw_market"])
    panel = pd.read_parquet(panel_file)
    with manifest_file.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    feature_columns = manifest["numeric_feature_columns"]

    quality = raw_data_quality(market)
    statistics = return_statistics(market)
    diagnostics = time_series_diagnostics(market)
    missing = feature_missingness(panel, feature_columns)
    balance = target_balance(panel)
    correlation = return_correlation(panel, int(config["eda"]["correlation_window_years"]))

    quality.to_csv(output / "data_quality.csv", index=False)
    statistics.to_csv(output / "return_statistics.csv", index=False)
    diagnostics.to_csv(output / "time_series_diagnostics.csv", index=False)
    missing.to_csv(output / "feature_missingness.csv", index=False)
    balance.to_csv(output / "target_balance.csv", index=False)
    correlation.to_csv(output / "return_correlation.csv")

    selected = [
        symbol for symbol in config["eda"]["selected_symbols"] if symbol in market["symbol"].unique()
    ]
    _save_coverage_plot(quality, output / "coverage.png")
    _save_price_plot(market, selected, output / "normalized_prices.png")
    _save_correlation_plot(correlation, output / "return_correlation.png")
    _save_distribution_plot(panel, selected, output / "return_distributions.png")
    _save_missingness_plot(
        missing, int(config["eda"]["top_missing_features"]), output / "feature_missingness.png"
    )
    _save_target_plot(balance, output / "target_balance.png")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": int(len(market)),
        "processed_rows": int(len(panel)),
        "symbol_count": int(panel["symbol"].nunique()),
        "feature_count": len(feature_columns),
        "raw_start": market["date"].min().date().isoformat(),
        "raw_end": market["date"].max().date().isoformat(),
        "processed_start": panel["date"].min().date().isoformat(),
        "processed_end": panel["date"].max().date().isoformat(),
        "max_feature_missing_fraction": float(missing["missing_fraction"].max()),
        "duplicate_market_keys": int(market.duplicated(["date", "symbol"]).sum()),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return _write_report(output, summary, quality, statistics, diagnostics, missing, balance)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pipeline.yaml")
    parser.add_argument("--panel", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run(args.config, args.panel)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
