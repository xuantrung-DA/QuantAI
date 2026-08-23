"""Horizon-1 OOF portfolio backtest with auditable execution costs and limits."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ANNUALIZATION = 252.0


def _performance(returns: pd.Series, turnover: pd.Series, costs: pd.Series) -> dict[str, float]:
    values = returns.astype(float)
    equity = (1.0 + values).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    volatility = float(values.std(ddof=1) * np.sqrt(ANNUALIZATION))
    annual_return = float(values.mean() * ANNUALIZATION)
    downside = values.loc[values < 0].std(ddof=1) * np.sqrt(ANNUALIZATION)
    return {
        "observations": int(len(values)),
        "annualized_return": annual_return,
        "annualized_volatility": volatility,
        "sharpe_zero_rf": annual_return / volatility if volatility > 0 else 0.0,
        "sortino_zero_rf": annual_return / downside if downside and downside > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((values > 0).mean()),
        "mean_daily_turnover": float(turnover.mean()),
        "total_cost_return": float(costs.sum()),
        "mean_daily_cost_bps": float(costs.mean() * 10_000),
        "terminal_equity": float(equity.iloc[-1]),
    }


def _project_weights(
    raw: pd.Series,
    adv: pd.Series,
    *,
    capital: float,
    gross_limit: float,
    position_limit: float,
    adv_fraction_limit: float,
) -> tuple[pd.Series, dict[str, int]]:
    weights = raw.fillna(0.0).clip(lower=0.0)
    if weights.sum() > 0:
        weights = weights / weights.sum() * gross_limit
    position_caps = pd.Series(position_limit, index=weights.index)
    liquidity_caps = (adv_fraction_limit * adv / capital).clip(lower=0.0)
    caps = pd.concat([position_caps, liquidity_caps], axis=1).min(axis=1)
    projected = weights.clip(upper=caps)
    if projected.sum() > gross_limit:
        projected *= gross_limit / projected.sum()
    audit = {
        "position_clips": int((weights > position_caps + 1e-12).sum()),
        "liquidity_clips": int((weights > liquidity_caps + 1e-12).sum()),
        "gross_violations_after": int(projected.sum() > gross_limit + 1e-10),
        "position_violations_after": int((projected > position_limit + 1e-10).sum()),
        "liquidity_violations_after": int((projected > liquidity_caps + 1e-10).sum()),
    }
    return projected, audit


def run_oof_backtest(
    oof: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    plan_sha256: str,
    capital: float = 1_000_000.0,
    gross_limit: float = 1.0,
    position_limit: float = 0.15,
    adv_fraction_limit: float = 0.02,
    commission_bps: float = 1.0,
    half_spread_bps: float = 2.0,
    slippage_bps: float = 1.0,
    impact_bps_at_full_adv_limit: float = 5.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    values = oof.loc[oof["horizon"] == 1].copy()
    values["as_of"] = pd.to_datetime(values["as_of"], errors="raise")
    ensemble = (
        values.groupby(["as_of", "symbol"], as_index=False)
        .agg(
            expected_return=("expected_return", "mean"),
            predicted_std=("predicted_std", "mean"),
            realized_return=("realized_return", "first"),
            experts=("model_id", "nunique"),
        )
    )
    if not ensemble["experts"].eq(values["model_id"].nunique()).all():
        raise ValueError("Incomplete expert coverage in OOF ensemble")
    features = panel.rename(columns={"date": "as_of"})[
        ["as_of", "symbol", "log_dollar_volume", "volatility_20"]
    ]
    features["as_of"] = pd.to_datetime(features["as_of"], errors="raise")
    ensemble = ensemble.merge(features, on=["as_of", "symbol"], validate="one_to_one")
    ensemble["adv"] = np.expm1(ensemble["log_dollar_volume"].clip(upper=30))

    strategy_rows: list[dict[str, Any]] = []
    shield_totals: dict[str, dict[str, int]] = {}
    for date, day in ensemble.groupby("as_of", sort=True):
        day = day.set_index("symbol")
        score = day["expected_return"] / day["predicted_std"].clip(lower=1e-4)
        positive_top = score.where(score > 0).nlargest(min(8, len(score)))
        raw_strategies = {
            "equal_weight": pd.Series(1.0, index=day.index),
            "inverse_volatility": 1.0 / day["volatility_20"].clip(lower=0.03),
            "forecast_risk_adjusted_top8": positive_top.reindex(day.index).fillna(0.0),
        }
        for strategy, raw in raw_strategies.items():
            weights, audit = _project_weights(
                raw,
                day["adv"],
                capital=capital,
                gross_limit=gross_limit,
                position_limit=position_limit,
                adv_fraction_limit=adv_fraction_limit,
            )
            shield = shield_totals.setdefault(strategy, {key: 0 for key in audit})
            for key, value in audit.items():
                shield[key] += value
            # The label is open(t+1)->close(t+1), so positions are entered and
            # exited each observation. Turnover is therefore round-trip gross.
            turnover_by_asset = 2.0 * weights.abs()
            participation = (weights.abs() * capital / day["adv"].clip(lower=1.0)).clip(0.0)
            linear_bps = commission_bps + half_spread_bps + slippage_bps
            impact_bps = impact_bps_at_full_adv_limit * np.sqrt(
                participation / max(adv_fraction_limit, 1e-9)
            )
            cost = float(
                (turnover_by_asset * (linear_bps + impact_bps) / 10_000.0).sum()
            )
            gross_return = float((weights * day["realized_return"]).sum())
            strategy_rows.append(
                {
                    "as_of": date,
                    "strategy": strategy,
                    "gross_return": gross_return,
                    "cost_return": cost,
                    "net_return": gross_return - cost,
                    "turnover": float(turnover_by_asset.sum()),
                    "gross_exposure": float(weights.abs().sum()),
                    "positions": int((weights.abs() > 0).sum()),
                }
            )
    daily = pd.DataFrame(strategy_rows)
    results = []
    for strategy, frame in daily.groupby("strategy", sort=True):
        gross = _performance(frame["gross_return"], frame["turnover"], pd.Series(0.0, index=frame.index))
        net = _performance(frame["net_return"], frame["turnover"], frame["cost_return"])
        results.append(
            {
                "strategy": strategy,
                "gross": gross,
                "net": net,
                "risk_shield_audit": shield_totals[strategy],
            }
        )
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha256,
        "source": "horizon_1_out_of_fold_predictions_only",
        "timing": "decision close t; enter open t+1; exit close t+1",
        "performance_claim_status": "research_evidence_not_live_or_final_holdout",
        "assumptions": {
            "capital": capital,
            "gross_limit": gross_limit,
            "position_limit": position_limit,
            "adv_fraction_limit": adv_fraction_limit,
            "commission_bps_per_leg": commission_bps,
            "half_spread_bps_per_leg": half_spread_bps,
            "slippage_bps_per_leg": slippage_bps,
            "impact_bps_at_full_adv_limit_per_leg": impact_bps_at_full_adv_limit,
        },
        "date_start": daily["as_of"].min().date().isoformat(),
        "date_end": daily["as_of"].max().date().isoformat(),
        "results": results,
        "rl_training_allowed": False,
    }
    return report, daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    oof = pd.read_parquet(args.oof)
    panel = pd.read_parquet(
        args.panel,
        columns=["date", "symbol", "log_dollar_volume", "volatility_20"],
    )
    report, daily = run_oof_backtest(oof, panel, plan_sha256=args.plan_sha256)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    daily.to_parquet(output.with_name("portfolio_daily.parquet"), index=False)
    print(json.dumps({"output": str(output), "strategies": len(report["results"]), "days": daily["as_of"].nunique()}, indent=2))


if __name__ == "__main__":
    main()
