from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from core.datasets import load_feature_manifest
from core.training.gate import TrainingDisabledError, assert_training_authorized
from core.training.context import load_training_panel, prepare_training_plan
from core.training.data import build_training_request, materialize_fold_data
from core.training.metrics import ResidualUncertainty, binary_metrics, regression_metrics
from core.training.plan import build_training_plan, sealed_boundary_from_manifest
from core.training.preflight import run_preflight
from core.training.readiness import run_tree_readiness
from core.training.runner import select_stage_jobs
from core.training.types import load_training_authorization, load_training_config
from core.validation.asset_holdout import AssetHoldoutSplitter
from core.validation.purged_walk_forward import PurgedWalkForwardSplitter
from core.validation.types import load_validation_config


def _real_plan():
    settings = load_training_config()
    manifest = load_feature_manifest(settings.feature_manifest_path)
    panel_index = pd.read_parquet(settings.panel_path, columns=["date", "symbol"])
    validation = load_validation_config(settings.validation_config_path)
    time_splitter = PurgedWalkForwardSplitter(validation)
    time_folds = time_splitter.split(panel_index["date"].unique())
    final_fold = sealed_boundary_from_manifest(manifest)
    asset_folds = AssetHoldoutSplitter(validation.asset_folds, validation.asset_seed).split(
        panel_index["symbol"].unique()
    )
    return settings, manifest, time_folds, asset_folds, final_fold


def test_training_gate_requires_cli_config_and_approval() -> None:
    settings = load_training_config()
    authorization = load_training_authorization(settings.authorization_path)
    assert authorization.enabled is False
    with pytest.raises(TrainingDisabledError, match="Execution flag missing"):
        assert_training_authorized(
            authorization,
            execute_requested=False,
            requested_stage="tree_pilot",
            plan_sha256="a" * 64,
            requested_jobs=12,
        )
    # Authorization behavior is a pure unit contract. Use a deterministic fake
    # plan hash so ordinary CI never depends on ignored research data.
    plan_sha256 = "c" * 64
    approved = replace(
        authorization,
        enabled=True,
        stage="tree_pilot",
        approval_reference="user-review-001",
        approved_plan_sha256=plan_sha256,
        maximum_jobs=12,
    )
    assert_training_authorized(
        approved,
        execute_requested=True,
        requested_stage="tree_pilot",
        plan_sha256=plan_sha256,
        requested_jobs=12,
    )
    with pytest.raises(TrainingDisabledError, match="scope"):
        assert_training_authorized(
            approved,
            execute_requested=True,
            requested_stage="tree_oof",
            plan_sha256=plan_sha256,
            requested_jobs=12,
        )
    with pytest.raises(TrainingDisabledError, match="plan hash"):
        assert_training_authorized(
            approved,
            execute_requested=True,
            requested_stage="tree_pilot",
            plan_sha256="b" * 64,
            requested_jobs=12,
        )
    with pytest.raises(TrainingDisabledError, match="pending user review"):
        assert_training_authorized(
            authorization,
            execute_requested=True,
            requested_stage="tree_pilot",
            plan_sha256="a" * 64,
            requested_jobs=12,
        )


@pytest.mark.real_data
def test_plan_is_deterministic_and_seals_final_fold() -> None:
    settings, manifest, time_folds, asset_folds, final_fold = _real_plan()
    first = build_training_plan(
        settings,
        manifest=manifest,
        time_folds=time_folds,
        asset_folds=asset_folds,
        sealed_time_folds=(final_fold,),
    )
    second = build_training_plan(
        settings,
        manifest=manifest,
        time_folds=time_folds,
        asset_folds=asset_folds,
        sealed_time_folds=(final_fold,),
    )
    assert [job.run_id for job in first.jobs] == [job.run_id for job in second.jobs]
    assert len(first.jobs) == 1155
    assert len(first.pilot_jobs) == 12
    assert len(select_stage_jobs(first, "tree_expanded")) == 180
    assert len(select_stage_jobs(first, "tree_oof")) == 660
    assert {fold.fold_id for fold in first.sealed_time_folds} == {"time_final"}
    assert first.sealed_time_folds[0].test_end == pd.Timestamp("2026-08-18")
    assert panel_index_date_max() < first.sealed_time_folds[0].validation_start
    assert not {job.time_fold_id for job in first.jobs}.intersection({"time_final"})
    assert not set(manifest["target_columns"]).intersection(first.feature_columns)


def panel_index_date_max() -> pd.Timestamp:
    settings = load_training_config()
    values = pd.read_parquet(settings.panel_path, columns=["date"])["date"]
    return pd.Timestamp(values.max())


@pytest.mark.real_data
def test_preflight_is_read_only_and_ready_for_review() -> None:
    report = run_preflight(load_training_config(), write_reports=False)
    assert report["status"] == "READY_FOR_REVIEW"
    assert report["training_invoked"] is False
    assert report["training_gate_enabled"] is False
    assert report["failures"] == []


@pytest.mark.real_data
def test_materialized_pilot_has_strict_asset_and_time_boundaries() -> None:
    settings = load_training_config()
    plan = prepare_training_plan(settings)
    panel = load_training_panel(settings, plan)
    request = build_training_request(plan.pilot_jobs[0], plan, settings)
    data = materialize_fold_data(panel, request)
    assert len(data.train) == 104420
    assert 0 < len(data.early_stopping_train) < len(data.train)
    assert len(data.early_stopping) == 2520
    assert len(data.validation) == 2120
    assert len(data.test) == 756
    assert not set(data.train["symbol"]).intersection(request.holdout_symbols)
    assert set(data.test["symbol"]) <= set(request.holdout_symbols)
    assert data.train["date"].max() < data.validation["date"].min() < data.test["date"].min()
    assert data.early_stopping_train["date"].max() < data.early_stopping["date"].min()


def test_metrics_and_uncertainty_are_finite() -> None:
    dates = pd.Series(pd.to_datetime(["2024-01-01"] * 3 + ["2024-01-02"] * 3))
    actual = pd.Series([-0.01, 0.0, 0.02, -0.02, 0.01, 0.03]).to_numpy()
    prediction = pd.Series([-0.005, 0.001, 0.015, -0.01, 0.005, 0.02]).to_numpy()
    regression = regression_metrics(actual, prediction, dates)
    binary = binary_metrics((actual > 0).astype(int), [0.2, 0.4, 0.8, 0.1, 0.6, 0.9])
    uncertainty = ResidualUncertainty.from_validation(
        actual, prediction, [0.1] * 6, floor=1e-4, feature_name="volatility_20"
    ).predict([0.05, 0.1, 0.3])
    assert all(pd.notna(list(regression.values())))
    assert all(pd.notna(list(binary.values())))
    assert (uncertainty > 0).all()
    assert uncertainty[0] < uncertainty[-1]


@pytest.mark.real_data
def test_tree_readiness_runs_full_fake_path_without_fit() -> None:
    report = run_tree_readiness(write_report=False)
    assert report["status"] == "TRAIN_READY_LOCKED"
    assert report["training_invoked"] is False
    assert report["estimators_fit"] == 0
    assert report["checks"]["fake_oof_partitions"] == 6
    assert report["checks"]["fake_oof_rows"] == 4536
