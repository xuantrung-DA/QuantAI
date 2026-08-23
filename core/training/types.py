"""Typed configuration contracts for the pre-training checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class ModelTrainingSpec:
    name: str
    family: str
    objectives: tuple[str, ...]
    horizons: tuple[int, ...]
    sequence_length: int
    relative_compute_units: float
    parameters: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.name or self.family not in {"tree", "deep_multitask"}:
            raise ValueError(f"Invalid model spec: {self.name!r}/{self.family!r}")
        allowed = {"regression", "binary"} if self.family == "tree" else {"multitask"}
        if not self.objectives or not set(self.objectives) <= allowed:
            raise ValueError(f"Objectives do not match family for {self.name}")
        if not self.horizons or any(value < 1 for value in self.horizons):
            raise ValueError(f"Invalid horizons for {self.name}")
        if self.sequence_length < 1 or self.relative_compute_units <= 0:
            raise ValueError(f"Invalid resource settings for {self.name}")


@dataclass(frozen=True)
class TrainingSettings:
    schema_version: int
    authorization_path: Path
    project_seed: int
    deterministic_torch: bool
    panel_path: Path
    feature_manifest_path: Path
    validation_config_path: Path
    feature_source: str
    excluded_features: tuple[str, ...]
    targets: dict[str, dict[int, str]]
    latest_time_folds: int
    reserve_final_time_folds: int
    cross_with_all_asset_folds: bool
    pilot_time_folds: int
    pilot_asset_folds: int
    expanded_time_folds: int
    expanded_asset_folds: int
    artifact_root: Path
    oof_root: Path
    report_root: Path
    keep_intermediate_fold_weights: bool
    estimated_oof_bytes_per_row: int
    estimated_tree_artifact_mb_per_job: float
    minimum_free_disk_gb: float
    recommended_free_disk_gb: float
    max_parallel_jobs: int
    max_retries: int
    tree_threads: int
    probability_calibration: str
    calibration_min_rows: int
    inner_early_stopping_days: int
    calibration_selection_fraction: float
    calibration_improvement_tolerance: float
    regression_target_scale_floor: float
    uncertainty_floor: float
    uncertainty_volatility_feature: str
    models: tuple[ModelTrainingSpec, ...]
    execution_order: tuple[str, ...]
    acceptance: dict[str, Any]
    config_path: Path

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported training schema: {self.schema_version}")
        if self.latest_time_folds < 2:
            raise ValueError("latest_time_folds must leave room for research and final holdout")
        if not 1 <= self.reserve_final_time_folds < self.latest_time_folds:
            raise ValueError("reserve_final_time_folds must be within selected folds")
        research_count = self.latest_time_folds - self.reserve_final_time_folds
        if not 1 <= self.pilot_time_folds <= research_count:
            raise ValueError("pilot_time_folds exceeds research folds")
        if self.pilot_asset_folds < 1:
            raise ValueError("pilot_asset_folds must be positive")
        if not self.pilot_time_folds <= self.expanded_time_folds <= research_count:
            raise ValueError("expanded_time_folds must be between pilot and research scope")
        if self.expanded_asset_folds < self.pilot_asset_folds:
            raise ValueError("expanded_asset_folds must include pilot asset scope")
        names = [model.name for model in self.models]
        if len(names) != len(set(names)):
            raise ValueError("Model names must be unique")
        if set(self.targets) != {"regression", "binary"}:
            raise ValueError("Both regression and binary target maps are required")
        if any(set(values) != {1, 5, 20} for values in self.targets.values()):
            raise ValueError("Target maps must cover horizons 1, 5 and 20")
        if self.max_parallel_jobs != 1:
            raise ValueError("Initial training runner is intentionally single-writer")
        if self.max_retries < 0 or self.tree_threads < 1:
            raise ValueError("Invalid retry/thread settings")
        if self.probability_calibration not in {"platt", "none"}:
            raise ValueError("Unsupported probability calibration")
        if self.calibration_min_rows < 20 or self.uncertainty_floor <= 0:
            raise ValueError("Invalid calibration/uncertainty settings")
        if self.inner_early_stopping_days < 20:
            raise ValueError("inner_early_stopping_days must be at least 20")
        if not 0.2 <= self.calibration_selection_fraction <= 0.8:
            raise ValueError("calibration_selection_fraction must be within [0.2, 0.8]")
        if self.calibration_improvement_tolerance < 0:
            raise ValueError("calibration_improvement_tolerance must be non-negative")
        if self.regression_target_scale_floor <= 0:
            raise ValueError("regression_target_scale_floor must be positive")


@dataclass(frozen=True)
class TrainingAuthorization:
    schema_version: int
    enabled: bool
    stage: str | None
    approval_reference: str | None
    approved_plan_sha256: str | None
    maximum_jobs: int
    allow_final_holdout: bool
    path: Path

    def __post_init__(self) -> None:
        if self.schema_version != 1 or self.maximum_jobs < 0:
            raise ValueError("Invalid training authorization schema")


def load_training_config(path: str | Path = "config/training.yaml") -> TrainingSettings:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    reproducibility = raw["reproducibility"]
    data = raw["data"]
    validation = raw["validation_plan"]
    artifacts = raw["artifacts"]
    runtime = raw["runtime"]

    targets = {
        objective: {int(horizon): str(column) for horizon, column in values.items()}
        for objective, values in data["targets"].items()
    }
    models = tuple(
        ModelTrainingSpec(
            name=str(item["name"]),
            family=str(item["family"]),
            objectives=tuple(str(value) for value in item["objectives"]),
            horizons=tuple(int(value) for value in item["horizons"]),
            sequence_length=int(item["sequence_length"]),
            relative_compute_units=float(item["relative_compute_units"]),
            parameters=dict(item.get("parameters", {})),
        )
        for item in raw["models"]
    )
    return TrainingSettings(
        schema_version=int(raw["schema_version"]),
        authorization_path=resolve_path(raw["authorization_path"]),
        project_seed=int(reproducibility["project_seed"]),
        deterministic_torch=bool(reproducibility.get("deterministic_torch", True)),
        panel_path=resolve_path(data["panel_path"]),
        feature_manifest_path=resolve_path(data["feature_manifest_path"]),
        validation_config_path=resolve_path(data["validation_config_path"]),
        feature_source=str(data["feature_source"]),
        excluded_features=tuple(str(value) for value in data.get("excluded_features", [])),
        targets=targets,
        latest_time_folds=int(validation["latest_time_folds"]),
        reserve_final_time_folds=int(validation["reserve_final_time_folds"]),
        cross_with_all_asset_folds=bool(validation["cross_with_all_asset_folds"]),
        pilot_time_folds=int(validation["pilot_time_folds"]),
        pilot_asset_folds=int(validation["pilot_asset_folds"]),
        expanded_time_folds=int(validation["expanded_time_folds"]),
        expanded_asset_folds=int(validation["expanded_asset_folds"]),
        artifact_root=resolve_path(artifacts["root"]),
        oof_root=resolve_path(artifacts["oof_root"]),
        report_root=resolve_path(artifacts["report_root"]),
        keep_intermediate_fold_weights=bool(artifacts["keep_intermediate_fold_weights"]),
        estimated_oof_bytes_per_row=int(artifacts["estimated_oof_bytes_per_row"]),
        estimated_tree_artifact_mb_per_job=float(
            artifacts["estimated_tree_artifact_mb_per_job"]
        ),
        minimum_free_disk_gb=float(artifacts["minimum_free_disk_gb"]),
        recommended_free_disk_gb=float(artifacts["recommended_free_disk_gb"]),
        max_parallel_jobs=int(runtime["max_parallel_jobs"]),
        max_retries=int(runtime["max_retries"]),
        tree_threads=int(runtime["tree_threads"]),
        probability_calibration=str(runtime["probability_calibration"]),
        calibration_min_rows=int(runtime["calibration_min_rows"]),
        inner_early_stopping_days=int(runtime["inner_early_stopping_days"]),
        calibration_selection_fraction=float(runtime["calibration_selection_fraction"]),
        calibration_improvement_tolerance=float(
            runtime["calibration_improvement_tolerance"]
        ),
        regression_target_scale_floor=float(runtime["regression_target_scale_floor"]),
        uncertainty_floor=float(runtime["uncertainty_floor"]),
        uncertainty_volatility_feature=str(runtime["uncertainty_volatility_feature"]),
        models=models,
        execution_order=tuple(str(value) for value in raw["execution_order"]),
        acceptance=dict(raw["acceptance"]),
        config_path=config_path,
    )


def load_training_authorization(
    path: str | Path = "config/training_authorization.yaml",
) -> TrainingAuthorization:
    authorization_path = resolve_path(path)
    with authorization_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    return TrainingAuthorization(
        schema_version=int(raw["schema_version"]),
        enabled=bool(raw["enabled"]),
        stage=str(raw["stage"]) if raw.get("stage") is not None else None,
        approval_reference=(
            str(raw["approval_reference"])
            if raw.get("approval_reference") is not None
            else None
        ),
        approved_plan_sha256=(
            str(raw["approved_plan_sha256"])
            if raw.get("approved_plan_sha256") is not None
            else None
        ),
        maximum_jobs=int(raw.get("maximum_jobs", 0)),
        allow_final_holdout=bool(raw.get("allow_final_holdout", False)),
        path=authorization_path,
    )
