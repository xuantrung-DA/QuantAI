"""Cost-aware, multi-period portfolio research on sealed-safe OOF predictions.

This module intentionally consumes only the research panel and expert OOF predictions.
It does not tune against or open the sealed ``time_final`` product.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from core.backtest.portfolio import _project_weights


TRADING_DAYS = 252.0
REQUIRED_OOF_COLUMNS = {
    "as_of",
    "symbol",
    "horizon",
    "model_id",
    "time_fold_id",
    "expected_return",
    "probability_up",
    "predicted_std",
}


@dataclass(frozen=True)
class CostAssumptions:
    capital: float = 1_000_000.0
    gross_limit: float = 1.0
    position_limit: float = 0.15
    adv_fraction_limit: float = 0.02
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    slippage_bps: float = 1.0
    impact_bps_at_full_adv_limit: float = 5.0


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    horizon: int
    rebalance_days: int
    top_k: int
    probability_floor: float
    confidence_quantile: float
    cost_buffer_bps: float
    uncertainty_buffer: float
    no_trade_band: float
    maximum_turnover: float
    forecast_tilt_strength: float = 1.0

    def __post_init__(self) -> None:
        if self.horizon not in {1, 5, 20}:
            raise ValueError("Unsupported prediction horizon")
        if self.rebalance_days < 1 or self.top_k < 1:
            raise ValueError("rebalance_days and top_k must be positive")
        if not 0.0 <= self.probability_floor <= 1.0:
            raise ValueError("probability_floor must be in [0, 1]")
        if not 0.0 <= self.confidence_quantile <= 1.0:
            raise ValueError("confidence_quantile must be in [0, 1]")
        if self.no_trade_band < 0 or self.maximum_turnover <= 0:
            raise ValueError("turnover controls must be positive")
        if not 0.0 <= self.forecast_tilt_strength <= 1.0:
            raise ValueError("forecast_tilt_strength must be in [0, 1]")


def load_experiment_config(path: str | Path) -> tuple[CostAssumptions, list[ExperimentSpec], dict[str, float]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assumptions = CostAssumptions(**raw["costs_and_limits"])
    experiments = [ExperimentSpec(**item) for item in raw["experiments"]]
    if len({item.name for item in experiments}) != len(experiments):
        raise ValueError("Experiment names must be unique")
    return assumptions, experiments, dict(raw["acceptance"])


def _execution_returns(panel: pd.DataFrame, holding_days: int) -> pd.DataFrame:
    """Build open-to-open forward returns known only for evaluation.

    A decision is made after close ``t`` and enters at adjusted open ``t+1``.
    The next rebalance is at adjusted open ``t+1+holding_days``. This creates
    contiguous holding periods and avoids pretending that retained positions are
    liquidated at every close.
    """

    required = {"date", "symbol", "open", "close", "adj_close", "log_dollar_volume", "volatility_20"}
    missing = required.difference(panel.columns)
    if missing:
        raise ValueError(f"Panel missing execution columns: {sorted(missing)}")
    values = panel[list(required)].copy()
    values["date"] = pd.to_datetime(values["date"], errors="raise")
    values = values.sort_values(["symbol", "date"]).reset_index(drop=True)
    adjustment = values["adj_close"] / values["close"].replace(0.0, np.nan)
    values["adjusted_open"] = values["open"] * adjustment
    grouped = values.groupby("symbol", sort=False)["adjusted_open"]
    entry = grouped.shift(-1)
    exit_price = grouped.shift(-(holding_days + 1))
    values["execution_return"] = exit_price / entry - 1.0
    values["adv"] = np.expm1(values["log_dollar_volume"].clip(upper=30.0))
    return values.rename(columns={"date": "as_of"})[
        ["as_of", "symbol", "execution_return", "adv", "volatility_20"]
    ]


def _signal_panel(oof: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    missing = REQUIRED_OOF_COLUMNS.difference(oof.columns)
    if missing:
        raise ValueError(f"OOF missing columns: {sorted(missing)}")
    subset = oof.loc[oof["horizon"].eq(horizon)].copy()
    if subset.empty:
        raise ValueError(f"No OOF predictions for horizon {horizon}")
    subset["as_of"] = pd.to_datetime(subset["as_of"], errors="raise")
    models = sorted(subset["model_id"].unique().tolist())
    keys = ["as_of", "symbol", "time_fold_id"]
    identity = subset[keys].drop_duplicates()
    if identity.duplicated(["as_of", "symbol"]).any():
        raise ValueError("A symbol/date maps to multiple time folds")
    wide = identity
    for model in models:
        model_rows = subset.loc[
            subset["model_id"].eq(model),
            keys + ["expected_return", "probability_up", "predicted_std"],
        ].rename(
            columns={
                "expected_return": f"expected_return__{model}",
                "probability_up": f"probability_up__{model}",
                "predicted_std": f"predicted_std__{model}",
            }
        )
        wide = wide.merge(model_rows, on=keys, how="inner", validate="one_to_one")
    if len(wide) != len(identity):
        raise ValueError("Experts do not have identical OOF coverage")
    for field in ("expected_return", "probability_up", "predicted_std"):
        columns = [f"{field}__{model}" for model in models]
        wide[f"{field}__ensemble"] = wide[columns].mean(axis=1)
    return wide.sort_values(["as_of", "symbol"]).reset_index(drop=True), models


def _forecast_weights(
    day: pd.DataFrame,
    source: str,
    spec: ExperimentSpec,
) -> pd.Series:
    expected = day[f"expected_return__{source}"].astype(float)
    probability = day[f"probability_up__{source}"].astype(float)
    uncertainty = day[f"predicted_std__{source}"].astype(float).clip(lower=1e-4)
    minimum_edge = spec.cost_buffer_bps / 10_000.0 + spec.uncertainty_buffer * uncertainty
    score = expected / uncertainty
    eligible = expected.gt(minimum_edge) & probability.ge(spec.probability_floor)
    if eligible.any():
        threshold = float(score.loc[eligible].quantile(spec.confidence_quantile))
        eligible &= score.ge(threshold)
    selected = score.where(eligible).nlargest(min(spec.top_k, int(eligible.sum())))
    raw = selected.clip(lower=0.0).reindex(day.index).fillna(0.0)
    return raw


def _forecast_tilt_weights(
    day: pd.DataFrame,
    source: str,
    spec: ExperimentSpec,
) -> pd.Series:
    """Create a fully invested, long-only active tilt around equal weight.

    This is the clean comparison for weak cross-sectional signals: the common
    market allocation is held constant and the model contributes only active
    overweight/underweight decisions.
    """

    expected = day[f"expected_return__{source}"].astype(float)
    probability = day[f"probability_up__{source}"].astype(float)
    uncertainty = day[f"predicted_std__{source}"].astype(float).clip(lower=1e-4)
    score = expected / uncertainty + 0.25 * (probability - 0.5)
    centered_rank = 2.0 * (score.rank(method="average", pct=True) - 0.5)
    base = pd.Series(1.0 / len(day), index=day.index)
    return base * (1.0 + spec.forecast_tilt_strength * centered_rank)


def _turnover_limited_target(
    desired: pd.Series,
    current: pd.Series,
    *,
    no_trade_band: float,
    maximum_turnover: float,
) -> pd.Series:
    desired, current = desired.align(current, join="outer", fill_value=0.0)
    delta = desired - current
    # Do not let a per-asset no-trade band strand the whole portfolio below its
    # intended risk budget after a turnover-capped ramp-up.
    gross_gap = abs(float(desired.sum() - current.sum()))
    if gross_gap <= no_trade_band:
        desired.loc[delta.abs() < no_trade_band] = current.loc[delta.abs() < no_trade_band]
    delta = desired - current
    turnover = float(delta.abs().sum())
    if turnover > maximum_turnover:
        desired = current + delta * (maximum_turnover / turnover)
    return desired.clip(lower=0.0)


def _enforce_caps_without_normalizing(
    weights: pd.Series,
    adv: pd.Series,
    *,
    assumptions: CostAssumptions,
) -> tuple[pd.Series, dict[str, int]]:
    """Re-apply hard caps without undoing cash or turnover decisions."""

    values = weights.fillna(0.0).clip(lower=0.0)
    position_caps = pd.Series(assumptions.position_limit, index=values.index)
    liquidity_caps = (
        assumptions.adv_fraction_limit * adv / assumptions.capital
    ).clip(lower=0.0)
    caps = pd.concat([position_caps, liquidity_caps], axis=1).min(axis=1)
    projected = values.clip(upper=caps)
    if projected.sum() > assumptions.gross_limit:
        projected *= assumptions.gross_limit / projected.sum()
    audit = {
        "position_clips": int((values > position_caps + 1e-12).sum()),
        "liquidity_clips": int((values > liquidity_caps + 1e-12).sum()),
        "gross_violations_after": int(projected.sum() > assumptions.gross_limit + 1e-10),
        "position_violations_after": int((projected > assumptions.position_limit + 1e-10).sum()),
        "liquidity_violations_after": int((projected > liquidity_caps + 1e-10).sum()),
    }
    return projected, audit


def _trade_cost(
    delta: pd.Series,
    adv: pd.Series,
    assumptions: CostAssumptions,
) -> float:
    traded = delta.abs()
    participation = (traded * assumptions.capital / adv.clip(lower=1.0)).clip(lower=0.0)
    linear_bps = assumptions.commission_bps + assumptions.half_spread_bps + assumptions.slippage_bps
    impact_bps = assumptions.impact_bps_at_full_adv_limit * np.sqrt(
        participation / max(assumptions.adv_fraction_limit, 1e-12)
    )
    return float((traded * (linear_bps + impact_bps) / 10_000.0).sum())


def _period_performance(
    returns: pd.Series,
    turnover: pd.Series,
    costs: pd.Series,
    rebalance_days: int,
) -> dict[str, float]:
    values = returns.astype(float)
    annualization = TRADING_DAYS / rebalance_days
    equity = (1.0 + values).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    volatility = float(values.std(ddof=1) * np.sqrt(annualization))
    annual_return = float(values.mean() * annualization)
    downside_sample = values.loc[values < 0]
    downside = float(downside_sample.std(ddof=1) * np.sqrt(annualization)) if len(downside_sample) > 1 else 0.0
    return {
        "observations": int(len(values)),
        "annualized_return": annual_return,
        "annualized_volatility": volatility,
        "sharpe_zero_rf": annual_return / volatility if volatility > 0 else 0.0,
        "sortino_zero_rf": annual_return / downside if downside > 0 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((values > 0).mean()),
        "mean_period_turnover": float(turnover.mean()),
        "mean_daily_turnover": float(turnover.mean() / rebalance_days),
        "total_cost_return": float(costs.sum()),
        "mean_period_cost_bps": float(costs.mean() * 10_000.0),
        "mean_daily_cost_bps": float(costs.mean() * 10_000.0 / rebalance_days),
        "terminal_equity": float(equity.iloc[-1]),
    }


def _fold_stability(frame: pd.DataFrame, rebalance_days: int) -> dict[str, Any]:
    rows = []
    for fold, values in frame.groupby("time_fold_id", sort=True):
        metrics = _period_performance(
            values["net_return"], values["turnover"], values["cost_return"], rebalance_days
        )
        rows.append(
            {
                "time_fold_id": fold,
                "observations": metrics["observations"],
                "annualized_return": metrics["annualized_return"],
                "sharpe_zero_rf": metrics["sharpe_zero_rf"],
                "compound_return": float((1.0 + values["net_return"]).prod() - 1.0),
            }
        )
    return {
        "folds": rows,
        "fold_count": len(rows),
        "worst_fold_sharpe": float(min(row["sharpe_zero_rf"] for row in rows)),
        "percent_folds_positive_return": float(
            100.0 * np.mean([row["compound_return"] > 0 for row in rows])
        ),
    }


def _strategy_names(models: Iterable[str]) -> list[str]:
    sources = ["ensemble", *models]
    return [
        "equal_weight",
        "inverse_volatility",
        *[f"forecast_{source}" for source in sources],
        *[f"forecast_tilt_{source}" for source in sources],
    ]


def run_cost_aware_backtest(
    oof: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    plan_sha256: str,
    experiments: list[ExperimentSpec],
    assumptions: CostAssumptions | None = None,
    acceptance: dict[str, float] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    assumptions = assumptions or CostAssumptions()
    acceptance = acceptance or {
        "reference_daily_cost_bps": 7.4299481192669425,
        "minimum_cost_reduction_fraction": 0.50,
        "minimum_net_sharpe": 0.0,
        "minimum_excess_sharpe": 0.25,
        "minimum_annualized_excess_return": 0.005,
        "minimum_positive_fold_percent": 60.0,
        "minimum_worst_fold_sharpe": -1.0,
        "rl_minimum_net_sharpe": 0.75,
        "rl_minimum_excess_sharpe": 0.50,
        "rl_minimum_annualized_excess_return": 0.02,
    }
    all_rows: list[dict[str, Any]] = []
    experiment_models: dict[str, list[str]] = {}
    shield_audits: dict[tuple[str, str], dict[str, int]] = {}

    for spec in experiments:
        signals, models = _signal_panel(oof, spec.horizon)
        experiment_models[spec.name] = models
        execution = _execution_returns(panel, spec.rebalance_days)
        values = signals.merge(execution, on=["as_of", "symbol"], how="left", validate="one_to_one")
        available_dates = values.loc[values["execution_return"].notna(), "as_of"].drop_duplicates().sort_values()
        rebalance_dates = set(available_dates.iloc[:: spec.rebalance_days].tolist())
        values = values.loc[values["as_of"].isin(rebalance_dates) & values["execution_return"].notna()]
        if values.empty:
            raise ValueError(f"No executable OOF rows for experiment {spec.name}")
        strategies = _strategy_names(models)
        current = {strategy: pd.Series(dtype=float) for strategy in strategies}

        for date, raw_day in values.groupby("as_of", sort=True):
            day = raw_day.set_index("symbol").sort_index()
            folds = day["time_fold_id"].unique()
            if len(folds) != 1:
                raise ValueError("A rebalance date spans multiple time folds")
            for strategy in strategies:
                if strategy == "equal_weight":
                    raw_target = pd.Series(1.0, index=day.index)
                elif strategy == "inverse_volatility":
                    raw_target = 1.0 / day["volatility_20"].clip(lower=0.03)
                elif strategy.startswith("forecast_tilt_"):
                    source = strategy.removeprefix("forecast_tilt_")
                    raw_target = _forecast_tilt_weights(day, source, spec)
                else:
                    source = strategy.removeprefix("forecast_")
                    raw_target = _forecast_weights(day, source, spec)
                desired, audit = _project_weights(
                    raw_target,
                    day["adv"],
                    capital=assumptions.capital,
                    gross_limit=assumptions.gross_limit,
                    position_limit=assumptions.position_limit,
                    adv_fraction_limit=assumptions.adv_fraction_limit,
                )
                previous = current[strategy].reindex(day.index).fillna(0.0)
                controlled = _turnover_limited_target(
                    desired,
                    previous,
                    no_trade_band=spec.no_trade_band,
                    maximum_turnover=spec.maximum_turnover,
                )
                target, second_audit = _enforce_caps_without_normalizing(
                    controlled,
                    day["adv"],
                    assumptions=assumptions,
                )
                delta = target - previous
                audit["turnover_limit_relaxations"] = 0
                second_audit["turnover_limit_relaxations"] = int(
                    delta.abs().sum() > spec.maximum_turnover + 1e-10
                )
                cost = _trade_cost(delta, day["adv"], assumptions)
                gross_return = float((target * day["execution_return"]).sum())
                portfolio_growth = max(1.0 + gross_return, 1e-9)
                end_weights = target * (1.0 + day["execution_return"]) / portfolio_growth
                current[strategy] = end_weights.replace([np.inf, -np.inf], 0.0).fillna(0.0)
                audit_key = (spec.name, strategy)
                totals = shield_audits.setdefault(audit_key, {key: 0 for key in audit})
                for key in totals:
                    totals[key] += audit[key] + second_audit[key]
                all_rows.append(
                    {
                        "experiment": spec.name,
                        "horizon": spec.horizon,
                        "rebalance_days": spec.rebalance_days,
                        "as_of": date,
                        "time_fold_id": folds[0],
                        "strategy": strategy,
                        "gross_return": gross_return,
                        "cost_return": cost,
                        "net_return": gross_return - cost,
                        "turnover": float(delta.abs().sum()),
                        "gross_exposure": float(target.abs().sum()),
                        "positions": int(target.abs().gt(1e-12).sum()),
                        "terminal_liquidation": False,
                        "turnover_limit_relaxed": bool(
                            second_audit["turnover_limit_relaxations"]
                        ),
                    }
                )

        # Charge liquidation once so the comparison does not hide an open terminal book.
        for strategy in strategies:
            mask = pd.Series([row["experiment"] == spec.name and row["strategy"] == strategy for row in all_rows])
            indices = np.flatnonzero(mask.to_numpy())
            if len(indices) == 0:
                continue
            last_index = int(indices[-1])
            last_date = all_rows[last_index]["as_of"]
            adv = values.loc[values["as_of"].eq(last_date)].set_index("symbol")["adv"]
            terminal = current[strategy].reindex(adv.index).fillna(0.0)
            liquidation_cost = _trade_cost(-terminal, adv, assumptions)
            all_rows[last_index]["cost_return"] += liquidation_cost
            all_rows[last_index]["net_return"] -= liquidation_cost
            all_rows[last_index]["turnover"] += float(terminal.abs().sum())
            all_rows[last_index]["terminal_liquidation"] = True

    periods = pd.DataFrame(all_rows).sort_values(["experiment", "strategy", "as_of"])
    results: list[dict[str, Any]] = []
    candidate_gates: list[dict[str, Any]] = []
    for spec in experiments:
        subset = periods.loc[periods["experiment"].eq(spec.name)]
        baseline = subset.loc[subset["strategy"].eq("equal_weight")].set_index("as_of")
        for strategy, frame in subset.groupby("strategy", sort=True):
            frame = frame.sort_values("as_of")
            gross = _period_performance(
                frame["gross_return"], frame["turnover"], pd.Series(0.0, index=frame.index), spec.rebalance_days
            )
            net = _period_performance(
                frame["net_return"], frame["turnover"], frame["cost_return"], spec.rebalance_days
            )
            stability = _fold_stability(frame, spec.rebalance_days)
            excess = frame.set_index("as_of")["net_return"] - baseline["net_return"]
            excess_metrics = _period_performance(
                excess, pd.Series(0.0, index=excess.index), pd.Series(0.0, index=excess.index), spec.rebalance_days
            )
            excess_frame = frame[["as_of", "time_fold_id"]].copy().set_index("as_of")
            excess_frame["net_return"] = excess
            excess_frame["turnover"] = 0.0
            excess_frame["cost_return"] = 0.0
            excess_stability = _fold_stability(excess_frame.reset_index(), spec.rebalance_days)
            result = {
                "experiment": spec.name,
                "strategy": strategy,
                "horizon": spec.horizon,
                "rebalance_days": spec.rebalance_days,
                "gross": gross,
                "net": net,
                "excess_vs_equal_weight": excess_metrics,
                "time_fold_stability": stability,
                "excess_time_fold_stability": excess_stability,
                "risk_shield_audit": shield_audits[(spec.name, strategy)],
            }
            results.append(result)
            if strategy.startswith("forecast_"):
                cost_reduction = 1.0 - net["mean_daily_cost_bps"] / acceptance["reference_daily_cost_bps"]
                zero_violations = all(
                    value == 0
                    for key, value in result["risk_shield_audit"].items()
                    if key.endswith("violations_after")
                )
                gate = {
                    "experiment": spec.name,
                    "strategy": strategy,
                    "net_sharpe": net["sharpe_zero_rf"],
                    "excess_sharpe_vs_equal_weight": excess_metrics["sharpe_zero_rf"],
                    "annualized_excess_return": excess_metrics["annualized_return"],
                    "cost_reduction_fraction": float(cost_reduction),
                    "worst_excess_fold_sharpe": excess_stability["worst_fold_sharpe"],
                    "percent_folds_positive_excess_return": excess_stability["percent_folds_positive_return"],
                    "zero_post_shield_violations": zero_violations,
                }
                gate["alpha_gate_pass"] = bool(
                    gate["net_sharpe"] > acceptance["minimum_net_sharpe"]
                    and gate["excess_sharpe_vs_equal_weight"] > acceptance["minimum_excess_sharpe"]
                    and gate["annualized_excess_return"] >= acceptance["minimum_annualized_excess_return"]
                    and gate["cost_reduction_fraction"] >= acceptance["minimum_cost_reduction_fraction"]
                    and gate["worst_excess_fold_sharpe"] >= acceptance["minimum_worst_fold_sharpe"]
                    and gate["percent_folds_positive_excess_return"] >= acceptance["minimum_positive_fold_percent"]
                    and zero_violations
                )
                gate["rl_gate_pass"] = bool(
                    gate["alpha_gate_pass"]
                    and gate["net_sharpe"] >= acceptance["rl_minimum_net_sharpe"]
                    and gate["excess_sharpe_vs_equal_weight"] >= acceptance["rl_minimum_excess_sharpe"]
                    and gate["annualized_excess_return"] >= acceptance["rl_minimum_annualized_excess_return"]
                )
                candidate_gates.append(gate)

    best = max(candidate_gates, key=lambda item: item["net_sharpe"])
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha256,
        "source": "horizon_5_20_out_of_fold_predictions_and_research_panel_only",
        "sealed_final_accessed": False,
        "timing": "decision after close t; rebalance adjusted open t+1; next rebalance adjusted open t+1+R",
        "performance_claim_status": "research_evidence_not_final_holdout_or_live",
        "selection_warning": "best candidate is descriptive on the same OOF research set and is not promoted",
        "assumptions": asdict(assumptions),
        "acceptance": acceptance,
        "experiments": [asdict(item) for item in experiments],
        "results": results,
        "candidate_gates": candidate_gates,
        "best_research_candidate": best,
        "alpha_gate_pass": bool(any(item["alpha_gate_pass"] for item in candidate_gates)),
        "rl_training_allowed": bool(any(item["rl_gate_pass"] for item in candidate_gates)),
    }
    return report, periods.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    assumptions, experiments, acceptance = load_experiment_config(args.config)
    oof = pd.read_parquet(args.oof)
    panel = pd.read_parquet(
        args.panel,
        columns=["date", "symbol", "open", "close", "adj_close", "log_dollar_volume", "volatility_20"],
    )
    report, periods = run_cost_aware_backtest(
        oof,
        panel,
        plan_sha256=args.plan_sha256,
        experiments=experiments,
        assumptions=assumptions,
        acceptance=acceptance,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    periods_path = output.with_name(f"{output.stem}_periods.parquet")
    periods.to_parquet(periods_path, index=False, compression="zstd")
    report["periods_artifact"] = {
        "path": str(periods_path),
        "rows": len(periods),
        "sha256": hashlib.sha256(periods_path.read_bytes()).hexdigest(),
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "experiments": len(experiments),
                "period_rows": len(periods),
                "alpha_gate_pass": report["alpha_gate_pass"],
                "rl_training_allowed": report["rl_training_allowed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
