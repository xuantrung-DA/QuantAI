"""Leakage-safe conversion from job/fold IDs to concrete panel partitions."""

from __future__ import annotations

import pandas as pd

from core.training.contracts import FoldData, TrainingRequest
from core.training.plan import TrainingJob, TrainingPlan
from core.training.types import TrainingSettings


def build_training_request(
    job: TrainingJob,
    plan: TrainingPlan,
    settings: TrainingSettings,
) -> TrainingRequest:
    time_fold = next(
        (fold for fold in plan.research_time_folds if fold.fold_id == job.time_fold_id),
        None,
    )
    asset_fold = next(
        (fold for fold in plan.asset_folds if fold.fold_id == job.asset_fold_id),
        None,
    )
    model = next((value for value in settings.models if value.name == job.model_name), None)
    if time_fold is None or asset_fold is None or model is None:
        raise KeyError(f"Cannot resolve job contracts: {job.run_id}")
    parameters = dict(model.parameters)
    if model.family == "tree":
        parameters["n_jobs"] = settings.tree_threads
    return TrainingRequest(
        run_id=job.run_id,
        model_name=job.model_name,
        family=job.family,
        objective=job.objective,
        horizon=job.horizon,
        feature_columns=plan.feature_columns,
        target_columns=job.target_columns,
        train_dates=time_fold.train_dates,
        validation_dates=time_fold.validation_dates,
        test_dates=time_fold.test_dates,
        train_symbols=asset_fold.train_symbols,
        holdout_symbols=asset_fold.holdout_symbols,
        seed=job.seed,
        parameters=parameters,
        sequence_length=job.sequence_length,
        time_fold_id=job.time_fold_id,
        asset_fold_id=job.asset_fold_id,
        relative_compute_units=job.relative_compute_units,
        uncertainty_feature=settings.uncertainty_volatility_feature,
        inner_early_stopping_days=settings.inner_early_stopping_days,
        purge_horizon=time_fold.purge_horizon,
        embargo_days=time_fold.embargo_days,
    )


def materialize_fold_data(panel: pd.DataFrame, request: TrainingRequest) -> FoldData:
    required = {
        "date",
        "symbol",
        *request.feature_columns,
        *request.target_columns,
    }
    missing = required - set(panel.columns)
    if missing:
        raise KeyError(f"Panel is missing training columns: {sorted(missing)}")
    values = panel.copy()
    values["date"] = pd.to_datetime(values["date"], errors="raise")
    values["symbol"] = values["symbol"].astype(str).str.upper()
    if values.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate date/symbol rows in training panel")

    target_valid = values[list(request.target_columns)].notna().all(axis=1)
    train = values.loc[
        values["date"].isin(request.train_dates)
        & values["symbol"].isin(request.train_symbols)
        & target_valid
    ]
    validation = values.loc[
        values["date"].isin(request.validation_dates)
        & values["symbol"].isin(request.train_symbols)
        & target_valid
    ]
    test = values.loc[
        values["date"].isin(request.test_dates)
        & values["symbol"].isin(request.holdout_symbols)
        & target_valid
    ]
    partitions = {
        "train": train,
        "validation": validation,
        "test": test,
    }
    if any(frame.empty for frame in partitions.values()):
        empty = [name for name, frame in partitions.items() if frame.empty]
        raise ValueError(f"Empty training partitions: {empty}")
    if set(train["symbol"]) & set(request.holdout_symbols):
        raise ValueError("Asset holdout leaked into training rows")
    if set(validation["symbol"]) & set(request.holdout_symbols):
        raise ValueError("Asset holdout leaked into validation rows")
    if not train["date"].max() < validation["date"].min() < test["date"].min():
        raise ValueError("Materialized partitions are not chronological")

    train_dates = tuple(sorted(train["date"].unique()))
    inner_days = min(request.inner_early_stopping_days, max(20, len(train_dates) // 5))
    gap = request.purge_horizon + request.embargo_days
    inner_validation_dates = train_dates[-inner_days:]
    inner_train_dates = train_dates[: -(inner_days + gap)]
    if not inner_train_dates:
        raise ValueError("Not enough outer-train history for nested early stopping")
    early_stopping_train = train.loc[train["date"].isin(inner_train_dates)]
    early_stopping = train.loc[train["date"].isin(inner_validation_dates)]
    if early_stopping_train.empty or early_stopping.empty:
        raise ValueError("Nested early-stopping partitions are empty")
    if not early_stopping_train["date"].max() < early_stopping["date"].min():
        raise ValueError("Nested early-stopping partitions are not chronological")

    return FoldData(
        train=train.sort_values(["date", "symbol"]).reset_index(drop=True),
        early_stopping_train=early_stopping_train.sort_values(["date", "symbol"]).reset_index(drop=True),
        early_stopping=early_stopping.sort_values(["date", "symbol"]).reset_index(drop=True),
        validation=validation.sort_values(["date", "symbol"]).reset_index(drop=True),
        test=test.sort_values(["date", "symbol"]).reset_index(drop=True),
    )
