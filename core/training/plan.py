"""Create a deterministic, sealed-final-fold expert training plan."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import pandas as pd

from core.training.lineage import (
    canonical_sha256,
    deterministic_run_id,
    sha256_file,
    source_snapshot_sha256,
)
from core.training.types import ModelTrainingSpec, TrainingSettings
from core.validation.asset_holdout import AssetFold
from core.validation.types import TimeFold


@dataclass(frozen=True)
class SealedTimeBoundary:
    """Metadata-only reference to data that research code must never read."""

    fold_id: str
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purge_horizon: int
    embargo_days: int

    def __post_init__(self) -> None:
        if not self.fold_id:
            raise ValueError("Sealed boundary fold_id must not be empty")
        if not self.validation_start <= self.validation_end < self.test_start <= self.test_end:
            raise ValueError("Sealed boundary dates are not chronological")
        if self.purge_horizon < 1 or self.embargo_days < 0:
            raise ValueError("Invalid sealed purge/embargo settings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "validation": {
                "start": self.validation_start.isoformat(),
                "end": self.validation_end.isoformat(),
            },
            "test": {
                "start": self.test_start.isoformat(),
                "end": self.test_end.isoformat(),
            },
            "purge_horizon": self.purge_horizon,
            "embargo_days": self.embargo_days,
            "data_accessed": False,
        }


def sealed_boundary_from_manifest(manifest: dict[str, Any]) -> SealedTimeBoundary:
    raw = manifest.get("sealed_final_boundary")
    if not isinstance(raw, dict):
        raise ValueError("Research manifest is missing sealed_final_boundary")
    return SealedTimeBoundary(
        fold_id=str(raw["fold_id"]),
        validation_start=pd.Timestamp(raw["validation_start"]),
        validation_end=pd.Timestamp(raw["validation_end"]),
        test_start=pd.Timestamp(raw["test_start"]),
        test_end=pd.Timestamp(raw["test_end"]),
        purge_horizon=int(raw["purge_horizon"]),
        embargo_days=int(raw["embargo_days"]),
    )


@dataclass(frozen=True)
class TrainingJob:
    run_id: str
    model_name: str
    family: str
    objective: str
    horizon: int
    sequence_length: int
    time_fold_id: str
    asset_fold_id: str
    seed: int
    target_columns: tuple[str, ...]
    relative_compute_units: float
    is_pilot: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "family": self.family,
            "objective": self.objective,
            "horizon": self.horizon,
            "sequence_length": self.sequence_length,
            "time_fold_id": self.time_fold_id,
            "asset_fold_id": self.asset_fold_id,
            "seed": self.seed,
            "target_columns": list(self.target_columns),
            "relative_compute_units": self.relative_compute_units,
            "is_pilot": self.is_pilot,
        }


@dataclass(frozen=True)
class TrainingPlan:
    panel_sha256: str
    config_sha256: str
    source_sha256: str
    feature_columns: tuple[str, ...]
    research_time_folds: tuple[TimeFold, ...]
    sealed_time_folds: tuple[SealedTimeBoundary, ...]
    asset_folds: tuple[AssetFold, ...]
    jobs: tuple[TrainingJob, ...]

    @property
    def pilot_jobs(self) -> tuple[TrainingJob, ...]:
        return tuple(job for job in self.jobs if job.is_pilot)

    @property
    def plan_sha256(self) -> str:
        return canonical_sha256(
            {
                "panel_sha256": self.panel_sha256,
                "config_sha256": self.config_sha256,
                "source_sha256": self.source_sha256,
                "features": self.feature_columns,
                "research_time_folds": [fold.to_dict() for fold in self.research_time_folds],
                "sealed_time_folds": [fold.to_dict() for fold in self.sealed_time_folds],
                "asset_folds": [
                    {
                        "fold_id": fold.fold_id,
                        "train": fold.train_symbols,
                        "holdout": fold.holdout_symbols,
                    }
                    for fold in self.asset_folds
                ],
                "jobs": [job.to_dict() for job in self.jobs],
            }
        )

    def summary(self) -> dict[str, Any]:
        return {
            "panel_sha256": self.panel_sha256,
            "config_sha256": self.config_sha256,
            "source_sha256": self.source_sha256,
            "plan_sha256": self.plan_sha256,
            "feature_count": len(self.feature_columns),
            "research_time_fold_ids": [fold.fold_id for fold in self.research_time_folds],
            "sealed_time_fold_ids": [fold.fold_id for fold in self.sealed_time_folds],
            "asset_fold_ids": [fold.fold_id for fold in self.asset_folds],
            "job_count": len(self.jobs),
            "pilot_job_count": len(self.pilot_jobs),
            "relative_compute_units": sum(job.relative_compute_units for job in self.jobs),
        }


def _job_seed(project_seed: int, components: tuple[object, ...]) -> int:
    raw = ":".join(str(value) for value in (project_seed, *components))
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def _target_columns(
    settings: TrainingSettings,
    model: ModelTrainingSpec,
    objective: str,
    horizon: int,
) -> tuple[str, ...]:
    if objective == "multitask":
        return (
            settings.targets["regression"][horizon],
            settings.targets["binary"][horizon],
        )
    return (settings.targets[objective][horizon],)


def build_training_plan(
    settings: TrainingSettings,
    *,
    manifest: dict[str, Any],
    time_folds: tuple[TimeFold, ...],
    asset_folds: tuple[AssetFold, ...],
    sealed_time_folds: tuple[SealedTimeBoundary, ...],
) -> TrainingPlan:
    research_needed = settings.latest_time_folds - settings.reserve_final_time_folds
    if len(time_folds) < research_needed:
        raise ValueError("Not enough walk-forward folds for configured training plan")
    if settings.pilot_asset_folds > len(asset_folds):
        raise ValueError("pilot_asset_folds exceeds available asset folds")
    if settings.expanded_asset_folds > len(asset_folds):
        raise ValueError("expanded_asset_folds exceeds available asset folds")

    if len(sealed_time_folds) != settings.reserve_final_time_folds:
        raise ValueError("Explicit sealed boundary count does not match configuration")
    sealed = sealed_time_folds
    first_sealed_validation = min(fold.validation_start for fold in sealed)
    candidates = tuple(
        fold for fold in time_folds if fold.test_dates[-1] < first_sealed_validation
    )
    if len(candidates) < research_needed:
        raise ValueError("Not enough non-overlapping research folds before final holdout")
    research = candidates[-research_needed:]
    pilot_times = set(fold.fold_id for fold in research[-settings.pilot_time_folds :])
    pilot_assets = set(fold.fold_id for fold in asset_folds[: settings.pilot_asset_folds])

    source_features = manifest.get(settings.feature_source)
    if not isinstance(source_features, list) or not source_features:
        raise ValueError(f"Manifest feature source missing: {settings.feature_source}")
    target_columns = set(manifest.get("target_columns", []))
    excluded = set(settings.excluded_features)
    features = tuple(
        str(value)
        for value in source_features
        if value not in excluded and value not in target_columns
    )
    if not features or target_columns.intersection(features):
        raise ValueError("Feature policy is empty or includes targets")

    panel_sha = str(manifest.get("panel_sha256", ""))
    if len(panel_sha) != 64:
        raise ValueError("Manifest does not contain a valid panel_sha256")
    config_sha = sha256_file(settings.config_path)
    source_sha = source_snapshot_sha256(settings.config_path.parent.parent)
    jobs: list[TrainingJob] = []
    seen: set[str] = set()
    for time_fold in research:
        for asset_fold in asset_folds:
            for model in settings.models:
                for objective in model.objectives:
                    for horizon in model.horizons:
                        seed = _job_seed(
                            settings.project_seed,
                            (
                                time_fold.fold_id,
                                asset_fold.fold_id,
                                model.name,
                                objective,
                                horizon,
                            ),
                        )
                        run_id = deterministic_run_id(
                            panel_sha256=panel_sha,
                            config_sha256=config_sha,
                            source_sha256=source_sha,
                            model_name=model.name,
                            objective=objective,
                            horizon=horizon,
                            time_fold_id=time_fold.fold_id,
                            asset_fold_id=asset_fold.fold_id,
                            seed=seed,
                        )
                        if run_id in seen:
                            raise ValueError(f"Duplicate deterministic run id: {run_id}")
                        seen.add(run_id)
                        jobs.append(
                            TrainingJob(
                                run_id=run_id,
                                model_name=model.name,
                                family=model.family,
                                objective=objective,
                                horizon=horizon,
                                sequence_length=model.sequence_length,
                                time_fold_id=time_fold.fold_id,
                                asset_fold_id=asset_fold.fold_id,
                                seed=seed,
                                target_columns=_target_columns(
                                    settings, model, objective, horizon
                                ),
                                relative_compute_units=model.relative_compute_units,
                                is_pilot=(
                                    time_fold.fold_id in pilot_times
                                    and asset_fold.fold_id in pilot_assets
                                    and model.family == "tree"
                                ),
                            )
                        )
    sealed_ids = {fold.fold_id for fold in sealed}
    if sealed_ids.intersection(job.time_fold_id for job in jobs):
        raise AssertionError("Sealed final fold leaked into research jobs")
    return TrainingPlan(
        panel_sha256=panel_sha,
        config_sha256=config_sha,
        source_sha256=source_sha,
        feature_columns=features,
        research_time_folds=research,
        sealed_time_folds=sealed,
        asset_folds=asset_folds,
        jobs=tuple(jobs),
    )


def plan_as_json(plan: TrainingPlan) -> str:
    return json.dumps(plan.summary(), indent=2, sort_keys=True)
