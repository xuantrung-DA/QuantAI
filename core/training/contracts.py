"""Trainer and evaluator interfaces; implementations remain swappable."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd


@dataclass(frozen=True)
class TrainingRequest:
    run_id: str
    model_name: str
    family: str
    objective: str
    horizon: int
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    train_dates: tuple[pd.Timestamp, ...]
    validation_dates: tuple[pd.Timestamp, ...]
    test_dates: tuple[pd.Timestamp, ...]
    train_symbols: tuple[str, ...]
    holdout_symbols: tuple[str, ...]
    seed: int
    parameters: dict[str, Any]
    sequence_length: int = 1
    time_fold_id: str = ""
    asset_fold_id: str = ""
    relative_compute_units: float = 1.0
    uncertainty_feature: str = "volatility_20"
    inner_early_stopping_days: int = 126
    purge_horizon: int = 20
    embargo_days: int = 5


@dataclass(frozen=True)
class FoldData:
    # Full outer-train partition, used for the final refit after iteration choice.
    train: pd.DataFrame
    # Inner partitions carved only from outer train for early stopping.
    early_stopping_train: pd.DataFrame
    early_stopping: pd.DataFrame
    # Outer validation is reserved for calibration/uncertainty only.
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass
class TrainingOutput:
    run_id: str
    model: Any
    calibrator: Any | None
    uncertainty: Any | None
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    predictions: pd.DataFrame
    best_iteration: int | None
    model_format: str
    target_scaler: Any | None = None
    diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True)
class EvaluationResult:
    run_id: str
    metrics: dict[str, float]
    prediction_rows: int
    artifact_path: Path | None
    prediction_path: Path | None = None
    artifact_sha256: str | None = None


class ExpertTrainer(Protocol):
    def fit(self, request: TrainingRequest, data: FoldData) -> TrainingOutput:
        """Fit exactly one fold job. The runner must check the safety gate first."""
        ...
