"""Leakage-safe walk-forward training for the lightweight hard router.

The router is pooled across assets and never receives ticker identity. Every
evaluation cell is held out in both time and asset-fold dimensions. Expert
predictions are all available offline to form loss labels, while the emitted OOF
row contains only the prediction of the single selected expert.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb

from core.predictions.oof_store import OOFPredictionStore
from core.training.metrics import binary_metrics, regression_metrics


KEYS = ["as_of", "symbol", "horizon", "time_fold_id", "asset_fold_id"]
PROHIBITED_FEATURE_TOKENS = ("target_", "realized", "loss", "symbol", "ticker")


@dataclass(frozen=True)
class RouterTrainingSettings:
    models: tuple[str, str]
    horizons: tuple[int, ...]
    minimum_prior_time_folds: int
    random_seed: int
    logistic_c: float
    maximum_iterations: int
    regression_loss_weight: float
    binary_loss_weight: float
    compute_penalty: float
    hysteresis_probability_margin: float
    features: tuple[str, ...]
    acceptance: dict[str, float]
    router_family: str = "logistic"
    minimum_router_confidence: float = 0.20


def load_router_training_settings(path: str | Path) -> RouterTrainingSettings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not raw.get("research_only") or raw.get("promotion_enabled"):
        raise ValueError("Router training config must remain research-only")
    if raw.get("allow_final_holdout"):
        raise ValueError("Router research cannot access the final holdout")
    models = tuple(raw["models"])
    if len(models) != 2:
        raise ValueError("The current lightweight router requires exactly two experts")
    features = tuple(raw["features"])
    if len(features) != len(set(features)):
        raise ValueError("Router features must be unique")
    for feature in features:
        if any(token in feature.lower() for token in PROHIBITED_FEATURE_TOKENS):
            raise ValueError(f"Prohibited router feature: {feature}")
    router_family = str(raw.get("router_family", "logistic"))
    if router_family not in {"logistic", "lightgbm_shallow"}:
        raise ValueError(f"Unsupported router family: {router_family}")
    return RouterTrainingSettings(
        models=(str(models[0]), str(models[1])),
        horizons=tuple(int(value) for value in raw["horizons"]),
        minimum_prior_time_folds=int(raw["minimum_prior_time_folds"]),
        random_seed=int(raw["random_seed"]),
        logistic_c=float(raw["logistic_c"]),
        maximum_iterations=int(raw["maximum_iterations"]),
        regression_loss_weight=float(raw["regression_loss_weight"]),
        binary_loss_weight=float(raw["binary_loss_weight"]),
        compute_penalty=float(raw["compute_penalty"]),
        hysteresis_probability_margin=float(raw["hysteresis_probability_margin"]),
        features=features,
        acceptance={key: float(value) for key, value in raw["acceptance"].items()},
        router_family=router_family,
        minimum_router_confidence=float(raw.get("minimum_router_confidence", 0.20)),
    )


def _wide_experts(oof: pd.DataFrame, settings: RouterTrainingSettings) -> pd.DataFrame:
    subset = oof.loc[
        oof["horizon"].isin(settings.horizons) & oof["model_id"].isin(settings.models)
    ].copy()
    subset["as_of"] = pd.to_datetime(subset["as_of"], errors="raise")
    models_found = tuple(sorted(subset["model_id"].unique().tolist()))
    if set(models_found) != set(settings.models):
        raise ValueError(f"Expected experts {settings.models}, found {models_found}")
    identity_columns = KEYS + ["pseudo_age", "realized_return", "realized_up"]
    identity = subset[identity_columns].drop_duplicates(KEYS)
    if len(identity) * len(settings.models) != len(subset):
        raise ValueError("Expert OOF coverage is incomplete or duplicated")
    wide = identity
    expert_fields = [
        "model_version",
        "trained_until",
        "expected_return",
        "probability_up",
        "predicted_std",
        "regression_loss",
        "brier_loss",
        "inference_latency_ms",
        "compute_cost",
        "feature_version",
        "data_version",
    ]
    for model in settings.models:
        rows = subset.loc[subset["model_id"].eq(model), KEYS + expert_fields].rename(
            columns={field: f"{field}__{model}" for field in expert_fields}
        )
        wide = wide.merge(rows, on=KEYS, how="inner", validate="one_to_one")
    return wide.sort_values(KEYS).reset_index(drop=True)


def _loss_columns(
    frame: pd.DataFrame,
    models: tuple[str, str],
    settings: RouterTrainingSettings,
    regression_scale: float,
    binary_scale: float,
) -> dict[str, np.ndarray]:
    losses: dict[str, np.ndarray] = {}
    for model in models:
        losses[model] = (
            settings.regression_loss_weight
            * frame[f"regression_loss__{model}"].to_numpy(dtype=float)
            / regression_scale
            + settings.binary_loss_weight
            * frame[f"brier_loss__{model}"].to_numpy(dtype=float)
            / binary_scale
            + settings.compute_penalty
            * frame[f"compute_cost__{model}"].to_numpy(dtype=float)
        )
    return losses


def _fit_router(
    train: pd.DataFrame,
    settings: RouterTrainingSettings,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    models = settings.models
    regression_values = np.concatenate(
        [train[f"regression_loss__{model}"].to_numpy(dtype=float) for model in models]
    )
    binary_values = np.concatenate(
        [train[f"brier_loss__{model}"].to_numpy(dtype=float) for model in models]
    )
    regression_scale = max(float(np.nanmedian(regression_values)), 1e-8)
    binary_scale = max(float(np.nanmedian(binary_values)), 1e-8)
    losses = _loss_columns(train, models, settings, regression_scale, binary_scale)
    first, second = models
    labels = (losses[second] < losses[first]).astype(int)
    gap = np.abs(losses[second] - losses[first])
    gap_scale = max(float(np.nanmedian(gap)), 1e-8)
    sample_weight = np.clip(gap / gap_scale, 0.1, 10.0)

    raw = train.loc[:, settings.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    medians = np.nanmedian(raw, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = np.where(np.isfinite(raw), raw, medians)
    means = filled.mean(axis=0)
    scales = filled.std(axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)
    standardized = (filled - means) / scales
    if len(np.unique(labels)) < 2:
        probability = float(labels[0])
        artifact = {
            "kind": "constant",
            "constant_probability_second": probability,
            "coef": [0.0] * len(settings.features),
            "intercept": float(20.0 if probability else -20.0),
        }
    elif settings.router_family == "logistic":
        estimator = LogisticRegression(
            C=settings.logistic_c,
            class_weight="balanced",
            max_iter=settings.maximum_iterations,
            random_state=settings.random_seed,
            solver="lbfgs",
        )
        estimator.fit(standardized, labels, sample_weight=sample_weight)
        artifact = {
            "kind": "logistic_regression",
            "coef": estimator.coef_[0].astype(float).tolist(),
            "intercept": float(estimator.intercept_[0]),
        }
    else:
        estimator = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=60,
            learning_rate=0.05,
            num_leaves=7,
            max_depth=3,
            min_child_samples=100,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=settings.random_seed,
            n_jobs=4,
            verbosity=-1,
        )
        estimator.fit(standardized, labels, sample_weight=sample_weight)
        artifact = {
            "kind": "lightgbm_shallow",
            "model_text": estimator.booster_.model_to_string(),
        }
    artifact.update(
        {
            "schema_version": 1,
            "features": list(settings.features),
            "medians": medians.astype(float).tolist(),
            "means": means.astype(float).tolist(),
            "scales": scales.astype(float).tolist(),
            "models": list(models),
            "regression_loss_scale": regression_scale,
            "binary_loss_scale": binary_scale,
            "training_rows": len(train),
            "positive_label_rate": float(labels.mean()),
        }
    )
    return artifact, losses[first], losses[second]


def _predict_probability(frame: pd.DataFrame, artifact: dict[str, Any]) -> np.ndarray:
    raw = frame.loc[:, artifact["features"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    medians = np.asarray(artifact["medians"], dtype=float)
    means = np.asarray(artifact["means"], dtype=float)
    scales = np.asarray(artifact["scales"], dtype=float)
    filled = np.where(np.isfinite(raw), raw, medians)
    standardized = (filled - means) / scales
    if artifact["kind"] == "lightgbm_shallow":
        booster = lgb.Booster(model_str=artifact["model_text"])
        return np.asarray(booster.predict(standardized), dtype=float)
    linear = standardized @ np.asarray(artifact["coef"], dtype=float)
    linear += float(artifact["intercept"])
    return 1.0 / (1.0 + np.exp(-np.clip(linear, -30.0, 30.0)))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_walk_forward_router(
    oof: pd.DataFrame,
    panel: pd.DataFrame,
    *,
    settings: RouterTrainingSettings,
    plan_sha256: str,
    artifact_root: str | Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    wide = _wide_experts(oof, settings)
    missing_features = set(settings.features).difference(panel.columns)
    if missing_features:
        raise ValueError(f"Panel missing router features: {sorted(missing_features)}")
    features = panel[["date", "symbol", *settings.features]].copy().rename(columns={"date": "as_of"})
    features["as_of"] = pd.to_datetime(features["as_of"], errors="raise")
    if features.duplicated(["as_of", "symbol"]).any():
        raise ValueError("Panel has duplicate router feature keys")
    wide = wide.merge(features, on=["as_of", "symbol"], how="left", validate="many_to_one")
    artifact_root = Path(artifact_root)
    routed_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    cell_audits: list[dict[str, Any]] = []

    for horizon in settings.horizons:
        horizon_frame = wide.loc[wide["horizon"].eq(horizon)].copy()
        time_folds = sorted(horizon_frame["time_fold_id"].unique().tolist())
        asset_folds = sorted(horizon_frame["asset_fold_id"].unique().tolist())
        for fold_index in range(settings.minimum_prior_time_folds, len(time_folds)):
            evaluation_fold = time_folds[fold_index]
            prior_folds = time_folds[:fold_index]
            for asset_fold in asset_folds:
                train = horizon_frame.loc[
                    horizon_frame["time_fold_id"].isin(prior_folds)
                    & horizon_frame["asset_fold_id"].ne(asset_fold)
                ].copy()
                test = horizon_frame.loc[
                    horizon_frame["time_fold_id"].eq(evaluation_fold)
                    & horizon_frame["asset_fold_id"].eq(asset_fold)
                ].copy()
                if train.empty or test.empty:
                    raise ValueError("Router time/asset cell is empty")
                if train["asset_fold_id"].eq(asset_fold).any():
                    raise AssertionError("Evaluation asset fold leaked into router training")
                if train["as_of"].max() >= test["as_of"].min():
                    raise AssertionError("Future OOF loss leaked into router training")
                artifact, _, _ = _fit_router(train, settings)
                artifact.update(
                    {
                        "plan_sha256": plan_sha256,
                        "horizon": horizon,
                        "evaluation_time_fold": evaluation_fold,
                        "held_out_asset_fold": asset_fold,
                        "training_time_folds": prior_folds,
                        "training_asset_folds": sorted(train["asset_fold_id"].unique().tolist()),
                        "trained_until": train["as_of"].max().isoformat(),
                    }
                )
                artifact_path = artifact_root / f"h{horizon}" / evaluation_fold / f"{asset_fold}.json"
                checksum = _write_json_atomic(artifact_path, artifact)
                probability_second = _predict_probability(test, artifact)
                first, second = settings.models
                eval_losses = _loss_columns(
                    test,
                    settings.models,
                    settings,
                    float(artifact["regression_loss_scale"]),
                    float(artifact["binary_loss_scale"]),
                )
                static_means = {
                    model: float(
                        _loss_columns(
                            train,
                            settings.models,
                            settings,
                            float(artifact["regression_loss_scale"]),
                            float(artifact["binary_loss_scale"]),
                        )[model].mean()
                    )
                    for model in settings.models
                }
                static_choice = min(static_means, key=lambda model: (static_means[model], model))
                selected: list[str] = []
                previous: dict[str, str] = {}
                margin = settings.hysteresis_probability_margin
                order = np.lexsort((test["symbol"].to_numpy(), test["as_of"].to_numpy()))
                for row_index in order:
                    symbol = str(test.iloc[row_index]["symbol"])
                    probability = float(probability_second[row_index])
                    confidence = 2.0 * abs(probability - 0.5)
                    prior = previous.get(symbol)
                    if confidence < settings.minimum_router_confidence:
                        choice = static_choice
                    elif prior is None:
                        choice = second if probability >= 0.5 else first
                    elif probability >= 0.5 + margin:
                        choice = second
                    elif probability <= 0.5 - margin:
                        choice = first
                    else:
                        choice = prior
                    selected.append((int(row_index), choice))
                    previous[symbol] = choice
                selected_by_position = dict(selected)
                choices = np.asarray([selected_by_position[index] for index in range(len(test))], dtype=object)
                choice_audit = test[["as_of", "symbol"]].reset_index(drop=True).copy()
                choice_audit["selected_expert"] = choices
                choice_audit["probability_xgboost"] = probability_second
                choice_audit["router_confidence"] = 2.0 * np.abs(probability_second - 0.5)
                choice_audit = choice_audit.sort_values(["symbol", "as_of"])
                choice_audit["previous_expert"] = choice_audit.groupby("symbol")["selected_expert"].shift(1)
                comparable = choice_audit["previous_expert"].notna()
                choice_audit["switched"] = comparable & choice_audit["selected_expert"].ne(choice_audit["previous_expert"])
                switch_rate = float(choice_audit.loc[comparable, "switched"].mean()) if comparable.any() else 0.0
                routed_loss = np.where(choices == first, eval_losses[first], eval_losses[second])
                static_loss = eval_losses[static_choice]
                oracle_loss = np.minimum(eval_losses[first], eval_losses[second])
                oracle_choice = np.where(eval_losses[second] < eval_losses[first], second, first)
                cell_audits.append(
                    {
                        "horizon": horizon,
                        "evaluation_time_fold": evaluation_fold,
                        "held_out_asset_fold": asset_fold,
                        "training_rows": len(train),
                        "test_rows": len(test),
                        "trained_until": train["as_of"].max().isoformat(),
                        "test_start": test["as_of"].min().isoformat(),
                        "static_choice": static_choice,
                        "routed_combined_loss": float(routed_loss.mean()),
                        "static_combined_loss": float(static_loss.mean()),
                        "oracle_combined_loss": float(oracle_loss.mean()),
                        "router_oracle_accuracy": float(np.mean(choices == oracle_choice)),
                        "selected_second_share": float(np.mean(choices == second)),
                        "switch_rate": switch_rate,
                        "artifact": str(artifact_path),
                        "artifact_sha256": checksum,
                    }
                )
                training_symbols = sorted(train["symbol"].unique().tolist())
                for _, decision in choice_audit.iterrows():
                    decision_rows.append(
                        {
                            "as_of": decision["as_of"],
                            "symbol": decision["symbol"],
                            "horizon": horizon,
                            "time_fold_id": evaluation_fold,
                            "asset_fold_id": asset_fold,
                            "selected_expert": decision["selected_expert"],
                            "probability_xgboost": float(decision["probability_xgboost"]),
                            "router_confidence": float(decision["router_confidence"]),
                            "previous_expert": decision["previous_expert"] if pd.notna(decision["previous_expert"]) else None,
                            "switched": bool(decision["switched"]),
                            "router_artifact_sha256": checksum,
                        }
                    )
                for position, (_, row) in enumerate(test.reset_index(drop=True).iterrows()):
                    choice = str(choices[position])
                    routed_rows.append(
                        {
                            "as_of": row["as_of"],
                            "symbol": row["symbol"],
                            "horizon": horizon,
                            "pseudo_age": row["pseudo_age"],
                            "model_id": "learned_router",
                            "model_version": f"router-logit-v1-h{horizon}-{evaluation_fold}-{asset_fold}",
                            "trained_until": train["as_of"].max(),
                            "time_fold_id": evaluation_fold,
                            "asset_fold_id": asset_fold,
                            "expected_return": row[f"expected_return__{choice}"],
                            "probability_up": row[f"probability_up__{choice}"],
                            "predicted_std": row[f"predicted_std__{choice}"],
                            "realized_return": row["realized_return"],
                            "realized_up": row["realized_up"],
                            "inference_latency_ms": row[f"inference_latency_ms__{choice}"],
                            "compute_cost": row[f"compute_cost__{choice}"],
                            "feature_version": "router-cheap-v1",
                            "data_version": row[f"data_version__{choice}"],
                            "training_universe_hash": OOFPredictionStore.training_universe_hash(training_symbols),
                        }
                    )

    routed = OOFPredictionStore.compute_losses(pd.DataFrame(routed_rows))
    routed = OOFPredictionStore.validate(routed)
    cells = pd.DataFrame(cell_audits)
    results = []
    for horizon, frame in routed.groupby("horizon", sort=True):
        horizon_cells = cells.loc[cells["horizon"].eq(horizon)]
        static_loss = float(np.average(horizon_cells["static_combined_loss"], weights=horizon_cells["test_rows"]))
        routed_loss = float(np.average(horizon_cells["routed_combined_loss"], weights=horizon_cells["test_rows"]))
        relative_improvement = (static_loss - routed_loss) / max(static_loss, 1e-12)
        fold_improvement = (
            horizon_cells.groupby("evaluation_time_fold")
            .apply(
                lambda value: np.average(value["routed_combined_loss"], weights=value["test_rows"])
                < np.average(value["static_combined_loss"], weights=value["test_rows"]),
                include_groups=False,
            )
        )
        metrics = {
            "regression": regression_metrics(
                frame["realized_return"].to_numpy(), frame["expected_return"].to_numpy(), frame["as_of"]
            ),
            "binary": binary_metrics(frame["realized_up"].to_numpy(), frame["probability_up"].to_numpy()),
        }
        gate = bool(
            horizon_cells["evaluation_time_fold"].nunique()
            >= settings.acceptance["minimum_evaluation_time_folds"]
            and relative_improvement >= settings.acceptance["minimum_relative_loss_improvement_vs_static"]
            and 100.0 * float(fold_improvement.mean())
            >= settings.acceptance["minimum_fold_cells_improved_percent"]
            and float(np.average(horizon_cells["switch_rate"], weights=horizon_cells["test_rows"]))
            <= settings.acceptance["maximum_switch_rate"]
        )
        results.append(
            {
                "horizon": int(horizon),
                "rows": len(frame),
                "evaluation_time_folds": int(horizon_cells["evaluation_time_fold"].nunique()),
                "asset_folds": int(horizon_cells["held_out_asset_fold"].nunique()),
                "routed_combined_loss": routed_loss,
                "static_combined_loss": static_loss,
                "relative_loss_improvement_vs_static": float(relative_improvement),
                "percent_time_folds_improved_vs_static": 100.0 * float(fold_improvement.mean()),
                "mean_router_oracle_accuracy": float(
                    np.average(horizon_cells["router_oracle_accuracy"], weights=horizon_cells["test_rows"])
                ),
                "mean_xgboost_selection_share": float(
                    np.average(horizon_cells["selected_second_share"], weights=horizon_cells["test_rows"])
                ),
                "mean_switch_rate": float(
                    np.average(horizon_cells["switch_rate"], weights=horizon_cells["test_rows"])
                ),
                "prediction_metrics": metrics,
                "router_predictive_gate_pass": gate,
            }
        )
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan_sha256,
        "source": "expert_oof_and_research_panel_only",
        "sealed_final_accessed": False,
        "research_only": True,
        "promotion_enabled": False,
        "protocol": "train on strictly prior time folds excluding evaluation asset fold",
        "features": list(settings.features),
        "cell_count": len(cells),
        "cells": cell_audits,
        "results": results,
        "router_predictive_gate_pass": bool(any(item["router_predictive_gate_pass"] for item in results)),
    }
    decisions = pd.DataFrame(decision_rows).sort_values(
        ["horizon", "time_fold_id", "asset_fold_id", "as_of", "symbol"]
    ).reset_index(drop=True)
    return report, routed, decisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--config", default="config/router_training.yaml")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    settings = load_router_training_settings(args.config)
    oof = pd.read_parquet(args.oof)
    panel = pd.read_parquet(args.panel, columns=["date", "symbol", *settings.features])
    root = Path(args.output_root)
    report, routed, decisions = train_walk_forward_router(
        oof,
        panel,
        settings=settings,
        plan_sha256=args.plan_sha256,
        artifact_root=root / "models",
    )
    manifest = OOFPredictionStore(root / "routed_oof.parquet").write(routed)
    report["routed_oof_manifest"] = manifest
    decisions_path = root / "routing_decisions.parquet"
    decisions.to_parquet(decisions_path, index=False, compression="zstd")
    report["routing_decisions"] = {
        "path": str(decisions_path),
        "rows": len(decisions),
        "sha256": hashlib.sha256(decisions_path.read_bytes()).hexdigest(),
    }
    _write_json_atomic(root / "router_report.json", report)
    print(
        json.dumps(
            {
                "output_root": str(root),
                "rows": len(routed),
                "cells": report["cell_count"],
                "router_predictive_gate_pass": report["router_predictive_gate_pass"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
