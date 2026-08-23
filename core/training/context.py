"""Shared loading of immutable panel, folds and deterministic training plan."""

from __future__ import annotations

import pandas as pd

from core.datasets import load_feature_manifest
from core.training.plan import (
    TrainingPlan,
    build_training_plan,
    sealed_boundary_from_manifest,
)
from core.training.types import TrainingSettings
from core.validation.asset_holdout import AssetHoldoutSplitter
from core.validation.purged_walk_forward import PurgedWalkForwardSplitter
from core.validation.types import load_validation_config


def prepare_training_plan(settings: TrainingSettings) -> TrainingPlan:
    manifest = load_feature_manifest(settings.feature_manifest_path)
    index = pd.read_parquet(settings.panel_path, columns=["date", "symbol"])
    validation = load_validation_config(settings.validation_config_path)
    time_splitter = PurgedWalkForwardSplitter(validation)
    time_folds = time_splitter.split(index["date"].unique())
    sealed_boundary = sealed_boundary_from_manifest(manifest)
    if pd.Timestamp(index["date"].max()) >= sealed_boundary.validation_start:
        raise ValueError("Research panel reaches into the sealed final boundary")
    asset_folds = AssetHoldoutSplitter(validation.asset_folds, validation.asset_seed).split(
        index["symbol"].unique()
    )
    return build_training_plan(
        settings,
        manifest=manifest,
        time_folds=time_folds,
        asset_folds=asset_folds,
        sealed_time_folds=(sealed_boundary,),
    )


def load_training_panel(settings: TrainingSettings, plan: TrainingPlan) -> pd.DataFrame:
    targets = sorted(
        {column for values in settings.targets.values() for column in values.values()}
    )
    metadata = ["asset_age_days"]
    columns = ["date", "symbol", *plan.feature_columns, *targets, *metadata]
    panel = pd.read_parquet(settings.panel_path, columns=list(dict.fromkeys(columns)))
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    panel["symbol"] = panel["symbol"].astype(str).str.upper()
    return panel
