"""Naive, static, ensemble and oracle benchmarks on expert OOF predictions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.training.metrics import binary_metrics, regression_metrics


KEYS = ["as_of", "symbol", "horizon", "time_fold_id", "asset_fold_id"]


def _score(
    frame: pd.DataFrame, regression_prediction: np.ndarray, probability: np.ndarray
) -> dict[str, Any]:
    return {
        "regression": regression_metrics(
            frame["realized_return"].to_numpy(), regression_prediction, frame["as_of"]
        ),
        "binary": binary_metrics(frame["realized_up"].to_numpy(), probability),
        "rows": len(frame),
    }


def _paired(oof: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    subset = oof.loc[oof["horizon"] == horizon].copy()
    models = sorted(subset["model_id"].unique().tolist())
    if len(models) < 2:
        raise ValueError("Router headroom requires at least two experts")
    identity = subset[KEYS + ["realized_return", "realized_up"]].drop_duplicates(KEYS)
    if identity.duplicated(KEYS).any():
        raise ValueError("OOF realized targets disagree across experts")
    wide = identity
    for model in models:
        columns = subset.loc[subset["model_id"] == model, KEYS + [
            "expected_return",
            "probability_up",
            "regression_loss",
            "brier_loss",
        ]].rename(
            columns={
                "expected_return": f"return__{model}",
                "probability_up": f"probability__{model}",
                "regression_loss": f"regression_loss__{model}",
                "brier_loss": f"brier_loss__{model}",
            }
        )
        wide = wide.merge(columns, on=KEYS, how="inner", validate="one_to_one")
    expected_rows = len(identity)
    if len(wide) != expected_rows:
        raise ValueError("Experts do not have identical OOF coverage")
    return wide.sort_values(KEYS).reset_index(drop=True), models


def _walk_forward_static(
    frame: pd.DataFrame, models: list[str], loss_prefix: str, prediction_prefix: str
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    folds = sorted(frame["time_fold_id"].unique().tolist())
    predictions = np.full(len(frame), np.nan, dtype=float)
    selections = []
    for index, fold in enumerate(folds[1:], start=1):
        prior = frame.loc[frame["time_fold_id"].isin(folds[:index])]
        losses = {
            model: float(prior[f"{loss_prefix}__{model}"].mean()) for model in models
        }
        selected = min(losses, key=lambda name: (losses[name], name))
        mask = frame["time_fold_id"].eq(fold).to_numpy()
        predictions[mask] = frame.loc[mask, f"{prediction_prefix}__{selected}"].to_numpy()
        selections.append(
            {"evaluation_fold": fold, "selected_model": selected, "prior_losses": losses}
        )
    return predictions, selections


def build_benchmark_report(
    oof: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    plan_sha256: str,
) -> dict[str, Any]:
    oof = oof.copy()
    oof["as_of"] = pd.to_datetime(oof["as_of"], errors="raise")
    panel = panel.rename(columns={"date": "as_of"}).copy()
    panel["as_of"] = pd.to_datetime(panel["as_of"], errors="raise")
    results = []
    router_gates = []
    for horizon in sorted(oof["horizon"].unique()):
        wide, models = _paired(oof, int(horizon))
        momentum_column = f"momentum_{int(horizon)}"
        features = panel[["as_of", "symbol", momentum_column]].drop_duplicates(
            ["as_of", "symbol"]
        )
        wide = wide.merge(features, on=["as_of", "symbol"], how="left", validate="many_to_one")
        if wide[momentum_column].isna().any():
            raise ValueError(f"Missing momentum baseline feature: {momentum_column}")
        folds = sorted(wide["time_fold_id"].unique().tolist())
        evaluation = wide.loc[wide["time_fold_id"].isin(folds[1:])].copy()

        static_return, regression_selections = _walk_forward_static(
            wide, models, "regression_loss", "return"
        )
        static_probability, binary_selections = _walk_forward_static(
            wide, models, "brier_loss", "probability"
        )
        evaluation_indices = evaluation.index.to_numpy()
        return_matrix = np.column_stack(
            [evaluation[f"return__{model}"].to_numpy() for model in models]
        )
        probability_matrix = np.column_stack(
            [evaluation[f"probability__{model}"].to_numpy() for model in models]
        )
        realized_return = evaluation["realized_return"].to_numpy()
        realized_up = evaluation["realized_up"].to_numpy()
        regression_oracle_indices = np.argmin(
            np.abs(return_matrix - realized_return[:, None]), axis=1
        )
        binary_oracle_indices = np.argmin(
            np.square(probability_matrix - realized_up[:, None]), axis=1
        )
        row_indices = np.arange(len(evaluation))
        oracle_return = return_matrix[row_indices, regression_oracle_indices]
        oracle_probability = probability_matrix[row_indices, binary_oracle_indices]
        momentum = evaluation[momentum_column].to_numpy(dtype=float)
        scale = np.nanmedian(np.abs(momentum))
        scale = max(float(scale), 1e-4)
        momentum_probability = 1.0 / (1.0 + np.exp(-np.clip(momentum / scale, -6, 6)))

        strategies = {
            "naive_zero_50": _score(
                evaluation, np.zeros(len(evaluation)), np.full(len(evaluation), 0.5)
            ),
            "naive_momentum": _score(evaluation, momentum, momentum_probability),
            "best_static_walk_forward": _score(
                evaluation,
                static_return[evaluation_indices],
                static_probability[evaluation_indices],
            ),
            "equal_weight_ensemble": _score(
                evaluation, return_matrix.mean(axis=1), probability_matrix.mean(axis=1)
            ),
            "row_oracle_upper_bound": _score(
                evaluation, oracle_return, oracle_probability
            ),
        }
        for model in models:
            strategies[f"expert_{model}"] = _score(
                evaluation,
                evaluation[f"return__{model}"].to_numpy(),
                evaluation[f"probability__{model}"].to_numpy(),
            )
        static = strategies["best_static_walk_forward"]
        oracle = strategies["row_oracle_upper_bound"]
        regression_headroom = (
            static["regression"]["huber"] - oracle["regression"]["huber"]
        ) / max(static["regression"]["huber"], 1e-12)
        binary_headroom = (
            static["binary"]["brier"] - oracle["binary"]["brier"]
        ) / max(static["binary"]["brier"], 1e-12)
        regression_win_share = {
            model: float(np.mean(regression_oracle_indices == index))
            for index, model in enumerate(models)
        }
        binary_win_share = {
            model: float(np.mean(binary_oracle_indices == index))
            for index, model in enumerate(models)
        }
        gate = {
            "horizon": int(horizon),
            "evaluation_time_folds": len(folds) - 1,
            "regression_oracle_relative_headroom": float(regression_headroom),
            "binary_oracle_relative_headroom": float(binary_headroom),
            "minimum_regression_expert_win_share": min(regression_win_share.values()),
            "minimum_binary_expert_win_share": min(binary_win_share.values()),
        }
        gate["learned_router_evidence_pass"] = bool(
            gate["evaluation_time_folds"] >= 5
            and regression_headroom >= 0.05
            and binary_headroom >= 0.01
            and gate["minimum_regression_expert_win_share"] >= 0.20
            and gate["minimum_binary_expert_win_share"] >= 0.20
        )
        router_gates.append(gate)
        results.append(
            {
                "horizon": int(horizon),
                "models": models,
                "evaluation_folds": folds[1:],
                "selection_protocol": "choose by all strictly earlier OOF time folds",
                "regression_static_selections": regression_selections,
                "binary_static_selections": binary_selections,
                "strategies": strategies,
                "oracle_win_share": {
                    "regression": regression_win_share,
                    "binary": binary_win_share,
                },
                "router_gate": gate,
            }
        )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha256,
        "source": "out_of_fold_predictions_only",
        "oracle_warning": "row oracle is unattainable and is used only as a headroom upper bound",
        "router_gate_policy": {
            "minimum_evaluation_time_folds": 5,
            "minimum_regression_relative_headroom": 0.05,
            "minimum_binary_relative_headroom": 0.01,
            "minimum_each_expert_win_share": 0.20,
        },
        "learned_router_open": bool(any(item["learned_router_evidence_pass"] for item in router_gates)),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    oof = pd.read_parquet(args.oof)
    horizons = sorted(oof["horizon"].unique())
    panel = pd.read_parquet(
        args.panel,
        columns=["date", "symbol", *[f"momentum_{int(value)}" for value in horizons]],
    )
    report = build_benchmark_report(oof, panel, plan_sha256=args.plan_sha256)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "learned_router_open": report["learned_router_open"]}, indent=2))


if __name__ == "__main__":
    main()
