"""OOF stability by time fold, asset holdout, symbol and market regime."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.training.metrics import binary_metrics, regression_metrics


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    regression = regression_metrics(
        frame["realized_return"].to_numpy(),
        frame["expected_return"].to_numpy(),
        frame["as_of"],
    )
    binary = binary_metrics(
        frame["realized_up"].to_numpy(), frame["probability_up"].to_numpy()
    )
    return {
        "roc_auc": binary["roc_auc"],
        "rank_ic": regression["rank_ic"],
        "r2": regression["r2"],
        "log_loss": binary["log_loss"],
        "brier": binary["brier"],
        "mae": regression["mae"],
    }


def _regime(frame: pd.DataFrame) -> pd.Series:
    stress = (frame["spy_volatility_20"] >= 0.25) | (
        frame["spy_drawdown_from_peak_60"] <= -0.10
    )
    trend_up = (frame["spy_momentum_20"] > 0.0) & (
        frame["spy_drawdown_from_peak_60"] > -0.05
    )
    return pd.Series(
        np.select([stress, trend_up], ["stress", "trend_up"], default="mixed"),
        index=frame.index,
    )


def _group_records(frame: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    records = []
    for value, group in frame.groupby(column, sort=True):
        records.append({column: str(value), "rows": len(group), **_metrics(group)})
    return records


def _cluster_bootstrap(
    frame: pd.DataFrame, *, seed: int, repetitions: int = 1000
) -> dict[str, list[float]]:
    keys = list(frame.groupby(["time_fold_id", "asset_fold_id"], sort=True).groups)
    block_metrics = {
        key: _metrics(frame.loc[index])
        for key, index in frame.groupby(
            ["time_fold_id", "asset_fold_id"], sort=True
        ).groups.items()
    }
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in ("roc_auc", "rank_ic", "r2")}
    for _ in range(repetitions):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        for name in samples:
            samples[name].append(
                float(np.mean([block_metrics[keys[int(index)]][name] for index in chosen]))
            )
    return samples


def build_stability_report(
    oof: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    plan_sha256: str,
    seed: int = 20260820,
    bootstrap_repetitions: int = 1000,
) -> dict[str, Any]:
    oof = oof.copy()
    oof["as_of"] = pd.to_datetime(oof["as_of"], errors="raise")
    panel = panel.rename(columns={"date": "as_of"}).copy()
    panel["as_of"] = pd.to_datetime(panel["as_of"], errors="raise")
    regime_features = panel[
        [
            "as_of",
            "symbol",
            "spy_volatility_20",
            "spy_drawdown_from_peak_60",
            "spy_momentum_20",
        ]
    ]
    oof = oof.merge(regime_features, on=["as_of", "symbol"], how="left", validate="many_to_one")
    if oof[["spy_volatility_20", "spy_drawdown_from_peak_60", "spy_momentum_20"]].isna().any().any():
        raise ValueError("Regime features are missing for OOF rows")
    oof["regime"] = _regime(oof)

    results = []
    for (model, horizon), group in oof.groupby(["model_id", "horizon"], sort=True):
        fold_cell = []
        for (time_fold, asset_fold), cell in group.groupby(
            ["time_fold_id", "asset_fold_id"], sort=True
        ):
            fold_cell.append(
                {
                    "time_fold_id": str(time_fold),
                    "asset_fold_id": str(asset_fold),
                    "rows": len(cell),
                    **_metrics(cell),
                }
            )
        samples = _cluster_bootstrap(
            group, seed=seed + int(horizon), repetitions=bootstrap_repetitions
        )
        pooled = _metrics(group)
        summary: dict[str, Any] = {}
        for metric in ("roc_auc", "rank_ic", "r2"):
            threshold = 0.5 if metric == "roc_auc" else 0.0
            cell_values = [float(item[metric]) for item in fold_cell]
            summary[metric] = {
                "fold_cell_mean": float(np.mean(cell_values)),
                "pooled_value": pooled[metric],
                "ci95": [
                    float(np.percentile(samples[metric], 2.5)),
                    float(np.percentile(samples[metric], 97.5)),
                ],
                "worst_fold_cell": float(min(cell_values)),
                "percent_fold_cells_positive": float(
                    100.0 * np.mean(np.asarray(cell_values) > threshold)
                ),
            }
        results.append(
            {
                "model": str(model),
                "horizon": int(horizon),
                "rows": len(group),
                "pooled_metrics": pooled,
                "key_stability": summary,
                "by_time_fold": _group_records(group, "time_fold_id"),
                "by_asset_fold": _group_records(group, "asset_fold_id"),
                "by_symbol": _group_records(group, "symbol"),
                "by_regime": _group_records(group, "regime"),
                "fold_cells": fold_cell,
            }
        )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha256,
        "source": "out_of_fold_predictions_only",
        "rows": len(oof),
        "time_folds": sorted(oof["time_fold_id"].unique().tolist()),
        "asset_folds": sorted(oof["asset_fold_id"].unique().tolist()),
        "bootstrap": {
            "method": "fold-cell metric clustered percentile bootstrap",
            "repetitions": bootstrap_repetitions,
            "seed": seed,
        },
        "regime_definition": {
            "stress": "SPY vol20 >= 25% or drawdown60 <= -10%",
            "trend_up": "not stress; SPY momentum20 > 0 and drawdown60 > -5%",
            "mixed": "remaining observations",
            "features": "causal values at as_of; fixed thresholds",
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    args = parser.parse_args()
    oof = pd.read_parquet(args.oof)
    panel = pd.read_parquet(
        args.panel,
        columns=[
            "date",
            "symbol",
            "spy_volatility_20",
            "spy_drawdown_from_peak_60",
            "spy_momentum_20",
        ],
    )
    report = build_stability_report(
        oof,
        panel,
        plan_sha256=args.plan_sha256,
        bootstrap_repetitions=args.bootstrap_repetitions,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "rows": report["rows"], "groups": len(report["results"])}, indent=2))


if __name__ == "__main__":
    main()
