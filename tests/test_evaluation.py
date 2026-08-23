from __future__ import annotations

import numpy as np
import pandas as pd

from core.evaluation.benchmarks import build_benchmark_report
from core.evaluation.stability import build_stability_report
from core.backtest.portfolio import run_oof_backtest
from core.backtest.cost_aware import (
    CostAssumptions,
    ExperimentSpec,
    run_cost_aware_backtest,
)
from core.predictions.oof_store import OOFPredictionStore


def _synthetic_oof() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    panel_rows = []
    dates = pd.date_range("2020-01-01", periods=12, freq="B")
    symbols = ("AAA", "BBB", "CCC", "DDD")
    for date_index, date in enumerate(dates):
        time_fold = f"time_{date_index // 2:03d}"
        for symbol_index, symbol in enumerate(symbols):
            asset_fold = f"asset_{symbol_index // 2:03d}"
            realized = 0.01 * (1 if (date_index + symbol_index) % 3 else -1)
            panel_rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "momentum_1": realized * 0.5,
                    "spy_volatility_20": 0.15 + 0.02 * (date_index % 3),
                    "spy_drawdown_from_peak_60": -0.02,
                    "spy_momentum_20": 0.01,
                    "log_dollar_volume": np.log1p(10_000_000.0),
                    "volatility_20": 0.15,
                }
            )
            for model, multiplier in (("lightgbm", 0.7), ("xgboost", 0.5)):
                prediction = realized * multiplier + 0.001 * (symbol_index - 1)
                probability = float(np.clip(0.5 + prediction * 10, 0.05, 0.95))
                rows.append(
                    {
                        "as_of": date,
                        "symbol": symbol,
                        "horizon": 1,
                        "model_id": model,
                        "time_fold_id": time_fold,
                        "asset_fold_id": asset_fold,
                        "expected_return": prediction,
                        "probability_up": probability,
                        "predicted_std": 0.02,
                        "realized_return": realized,
                        "realized_up": int(realized > 0),
                    }
                )
    oof = OOFPredictionStore.compute_losses(pd.DataFrame(rows))
    return oof, pd.DataFrame(panel_rows)


def test_stability_and_benchmark_reports_are_oof_scoped() -> None:
    oof, panel = _synthetic_oof()
    stability = build_stability_report(
        oof, panel, plan_sha256="a" * 64, bootstrap_repetitions=20
    )
    benchmarks = build_benchmark_report(oof, panel, plan_sha256="a" * 64)
    assert stability["rows"] == len(oof)
    assert len(stability["results"]) == 2
    assert benchmarks["source"] == "out_of_fold_predictions_only"
    assert benchmarks["results"][0]["router_gate"]["evaluation_time_folds"] == 5
    assert "row oracle is unattainable" in benchmarks["oracle_warning"]


def test_oof_backtest_applies_costs_and_hard_limits() -> None:
    oof, panel = _synthetic_oof()
    report, daily = run_oof_backtest(oof, panel, plan_sha256="a" * 64)
    assert len(report["results"]) == 3
    assert (daily["cost_return"] > 0).all()
    assert (daily["net_return"] < daily["gross_return"]).all()
    assert all(
        result["risk_shield_audit"]["position_violations_after"] == 0
        for result in report["results"]
    )
    assert report["rl_training_allowed"] is False


def test_cost_aware_backtest_holds_positions_and_reports_gates() -> None:
    oof, panel = _synthetic_oof()
    oof = pd.concat(
        [
            oof.assign(horizon=5),
            oof.assign(horizon=20),
        ],
        ignore_index=True,
    )
    prices = []
    dates = pd.date_range("2019-12-30", periods=40, freq="B")
    for symbol_index, symbol in enumerate(("AAA", "BBB", "CCC", "DDD")):
        for date_index, date in enumerate(dates):
            price = 100.0 * (1.0 + 0.0005 * (symbol_index + 1)) ** date_index
            prices.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": price,
                    "close": price,
                    "adj_close": price,
                    "log_dollar_volume": np.log1p(10_000_000.0),
                    "volatility_20": 0.15,
                }
            )
    execution_panel = pd.DataFrame(prices)
    spec = ExperimentSpec(
        name="test_h5",
        horizon=5,
        rebalance_days=5,
        top_k=2,
        probability_floor=0.50,
        confidence_quantile=0.0,
        cost_buffer_bps=0.0,
        uncertainty_buffer=0.0,
        no_trade_band=0.01,
        maximum_turnover=0.30,
    )
    report, periods = run_cost_aware_backtest(
        oof,
        execution_panel,
        plan_sha256="a" * 64,
        experiments=[spec],
        assumptions=CostAssumptions(),
    )
    assert report["sealed_final_accessed"] is False
    assert report["source"].startswith("horizon_5_20_out_of_fold")
    assert len(report["candidate_gates"]) == 6
    assert periods["rebalance_days"].eq(5).all()
    ordinary = periods.loc[
        ~periods["terminal_liquidation"] & ~periods["turnover_limit_relaxed"]
    ]
    assert ordinary["turnover"].max() <= 0.30 + 1e-10
    assert all(
        not any(
            value
            for key, value in item["risk_shield_audit"].items()
            if key.endswith("violations_after")
        )
        for item in report["results"]
    )
