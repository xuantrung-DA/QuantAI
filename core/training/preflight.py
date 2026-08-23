"""Read-only data/compute audit and manifest materialization before any fit call."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from core.datasets import load_feature_manifest
from core.training.lineage import sha256_file
from core.training.plan import (
    TrainingPlan,
    build_training_plan,
    sealed_boundary_from_manifest,
)
from core.training.types import (
    TrainingSettings,
    load_training_authorization,
    load_training_config,
)
from core.validation.asset_holdout import AssetHoldoutSplitter
from core.validation.purged_walk_forward import PurgedWalkForwardSplitter
from core.validation.types import load_validation_config


REQUIRED_PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "torch",
    "PyYAML",
)
OPTIONAL_PACKAGES = ("optuna", "cvxpy", "gymnasium", "stable-baselines3")


def _versions(packages: tuple[str, ...]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _compute_inventory() -> dict[str, Any]:
    inventory: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_devices": [],
    }
    try:
        import torch

        inventory["torch"] = torch.__version__
        inventory["cuda_available"] = torch.cuda.is_available()
        inventory["cuda_device_count"] = torch.cuda.device_count()
        devices: list[dict[str, Any]] = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_gb": round(properties.total_memory / 1024**3, 2),
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
        inventory["cuda_devices"] = devices
    except Exception as exc:  # pragma: no cover - machine-dependent diagnostic
        inventory["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    return inventory


def _fold_payload(plan: TrainingPlan) -> dict[str, Any]:
    return {
        "research_time_folds": [fold.to_dict() for fold in plan.research_time_folds],
        "sealed_final_time_folds": [fold.to_dict() for fold in plan.sealed_time_folds],
        "asset_folds": [
            {
                "fold_id": fold.fold_id,
                "train_symbols": list(fold.train_symbols),
                "holdout_symbols": list(fold.holdout_symbols),
                "holdout_groups": list(fold.holdout_groups),
            }
            for fold in plan.asset_folds
        ],
    }


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _estimate_oof_rows(panel: pd.DataFrame, plan: TrainingPlan) -> int:
    total = 0
    # One standardized ExpertPrediction row combines return + probability.
    prediction_streams = sum(len(model.horizons) for model in _unique_models(plan))
    for fold in plan.research_time_folds:
        dates = set(fold.test_dates)
        total += int(panel["date"].isin(dates).sum()) * prediction_streams
    return total


def _unique_models(plan: TrainingPlan) -> tuple[Any, ...]:
    # Minimal model/horizon views recovered from the job manifest.
    grouped: dict[str, set[int]] = {}
    for job in plan.jobs:
        grouped.setdefault(job.model_name, set()).add(job.horizon)
    return tuple(
        type("ModelView", (), {"name": name, "horizons": tuple(sorted(horizons))})
        for name, horizons in sorted(grouped.items())
    )


def run_preflight(
    settings: TrainingSettings | None = None,
    *,
    write_reports: bool = True,
) -> dict[str, Any]:
    settings = settings or load_training_config()
    failures: list[str] = []
    warnings: list[str] = []

    for path, label in (
        (settings.panel_path, "panel"),
        (settings.feature_manifest_path, "feature manifest"),
        (settings.validation_config_path, "validation config"),
    ):
        if not path.exists():
            failures.append(f"Missing {label}: {path}")
    if failures:
        return {
            "status": "BLOCKED",
            "training_invoked": False,
            "failures": failures,
            "warnings": warnings,
        }

    manifest = load_feature_manifest(settings.feature_manifest_path)
    actual_panel_sha = sha256_file(settings.panel_path)
    expected_panel_sha = str(manifest.get("panel_sha256", ""))
    if actual_panel_sha != expected_panel_sha:
        failures.append("Panel checksum does not match feature manifest")

    expected_features = list(manifest.get(settings.feature_source, []))
    configured_targets = sorted(
        column for objective in settings.targets.values() for column in objective.values()
    )
    columns = [
        "date",
        "symbol",
        *sorted(set(expected_features)),
        *sorted(set(configured_targets)),
    ]
    panel = pd.read_parquet(settings.panel_path, columns=list(dict.fromkeys(columns)))
    panel["date"] = pd.to_datetime(panel["date"], errors="raise")
    panel["symbol"] = panel["symbol"].astype(str).str.upper()

    duplicate_rows = int(panel.duplicated(["date", "symbol"]).sum())
    if duplicate_rows:
        failures.append(f"Duplicate (date, symbol) rows: {duplicate_rows}")
    if len(panel) != int(manifest.get("rows", -1)):
        failures.append("Panel row count does not match feature manifest")
    missing_targets = sorted(set(configured_targets) - set(panel.columns))
    if missing_targets:
        failures.append(f"Configured targets missing from panel: {missing_targets}")

    validation_settings = load_validation_config(settings.validation_config_path)
    time_splitter = PurgedWalkForwardSplitter(validation_settings)
    time_folds = time_splitter.split(panel["date"].unique())
    sealed_boundary = sealed_boundary_from_manifest(manifest)
    for fold in time_folds:
        violations = time_splitter.leakage_violations(fold, panel["date"].unique())
        if violations:
            failures.append(f"{fold.fold_id} time leakage: {list(violations)}")
    if panel["date"].max() >= sealed_boundary.validation_start:
        failures.append("Research panel reaches into the sealed final boundary")
    redaction = manifest.get("target_redaction", {})
    if not redaction:
        failures.append("Research manifest has no target-redaction contract")
    else:
        redaction_start = pd.Timestamp(redaction["start"])
        tail = panel.loc[panel["date"] >= redaction_start, configured_targets]
        if not tail.empty and tail.notna().any().any():
            failures.append("Targets remain populated in the sealed-boundary purge tail")
    asset_folds = AssetHoldoutSplitter(
        validation_settings.asset_folds,
        validation_settings.asset_seed,
    ).split(panel["symbol"].unique())
    for fold in asset_folds:
        if set(fold.train_symbols) & set(fold.holdout_symbols):
            failures.append(f"{fold.fold_id} has asset overlap")

    plan = build_training_plan(
        settings,
        manifest=manifest,
        time_folds=time_folds,
        asset_folds=asset_folds,
        sealed_time_folds=(sealed_boundary,),
    )
    all_targets = set(manifest.get("target_columns", []))
    leaked_targets = sorted(all_targets.intersection(plan.feature_columns))
    if leaked_targets:
        failures.append(f"Targets included as features: {leaked_targets}")
    authorization = load_training_authorization(settings.authorization_path)
    if authorization.enabled:
        warnings.append("Training authorization is currently enabled")
    if any(job.time_fold_id in {fold.fold_id for fold in plan.sealed_time_folds} for job in plan.jobs):
        failures.append("Sealed final fold appears in a research job")

    required_versions = _versions(REQUIRED_PACKAGES)
    optional_versions = _versions(OPTIONAL_PACKAGES)
    missing_required = [name for name, version in required_versions.items() if version is None]
    if missing_required:
        failures.append(f"Required Python packages missing: {missing_required}")
    missing_optional = [name for name, version in optional_versions.items() if version is None]
    if missing_optional:
        warnings.append(f"Later-stage optional packages missing: {missing_optional}")

    project_root = settings.config_path.parent.parent
    disk = shutil.disk_usage(project_root)
    free_disk_gb = disk.free / 1024**3
    if free_disk_gb < settings.minimum_free_disk_gb:
        failures.append(
            f"Free disk {free_disk_gb:.1f} GB is below hard minimum "
            f"{settings.minimum_free_disk_gb:.1f} GB"
        )
    elif free_disk_gb < settings.recommended_free_disk_gb:
        warnings.append(
            f"Free disk {free_disk_gb:.1f} GB is below recommended "
            f"{settings.recommended_free_disk_gb:.1f} GB; retain OOF/metrics but prune fold weights"
        )

    selected_features = list(plan.feature_columns)
    feature_missingness = panel[selected_features].isna().mean().sort_values(ascending=False)
    target_coverage = {
        column: {
            "non_null_rows": int(panel[column].notna().sum()),
            "coverage": round(float(panel[column].notna().mean()), 6),
            "positive_rate": (
                round(float(panel[column].dropna().mean()), 6)
                if column.startswith("target_up_")
                else None
            ),
        }
        for column in configured_targets
    }
    oof_rows = _estimate_oof_rows(panel, plan)
    oof_gb = oof_rows * settings.estimated_oof_bytes_per_row / 1024**3
    tree_jobs = sum(job.family == "tree" for job in plan.jobs)
    estimated_tree_artifact_gb = (
        tree_jobs * settings.estimated_tree_artifact_mb_per_job / 1024
    )
    compute = _compute_inventory()
    if not compute.get("cuda_available"):
        warnings.append("CUDA unavailable; deep expert pilot will require CPU or another machine")

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "BLOCKED" if failures else "READY_FOR_REVIEW",
        "training_invoked": False,
        "training_gate_enabled": authorization.enabled,
        "approval_reference": authorization.approval_reference,
        "authorization_stage": authorization.stage,
        "approved_plan_sha256": authorization.approved_plan_sha256,
        "failures": failures,
        "warnings": warnings,
        "data": {
            "panel_path": str(settings.panel_path),
            "panel_sha256": actual_panel_sha,
            "rows": len(panel),
            "symbols": int(panel["symbol"].nunique()),
            "unique_dates": int(panel["date"].nunique()),
            "start": panel["date"].min().date().isoformat(),
            "end": panel["date"].max().date().isoformat(),
            "duplicate_date_symbol_rows": duplicate_rows,
            "feature_count": len(plan.feature_columns),
            "excluded_features": list(settings.excluded_features),
            "top_feature_missingness": {
                str(key): round(float(value), 6)
                for key, value in feature_missingness.head(20).items()
            },
            "target_coverage": target_coverage,
        },
        "validation": {
            "all_time_folds": len(time_folds),
            **plan.summary(),
        },
        "storage": {
            "free_disk_gb": round(free_disk_gb, 2),
            "minimum_free_disk_gb": settings.minimum_free_disk_gb,
            "recommended_free_disk_gb": settings.recommended_free_disk_gb,
            "estimated_oof_rows": oof_rows,
            "estimated_oof_gb": round(oof_gb, 4),
            "estimated_tree_artifact_gb": round(estimated_tree_artifact_gb, 3),
            "keep_intermediate_fold_weights": settings.keep_intermediate_fold_weights,
        },
        "dependencies": {
            "required": required_versions,
            "optional": optional_versions,
        },
        "compute": compute,
        "acceptance": settings.acceptance,
        "next_authorized_step": "tree_pilot_after_explicit_user_approval",
    }

    if write_reports:
        output = settings.report_root
        output.mkdir(parents=True, exist_ok=True)
        _atomic_json(output / "preflight_report.json", report)
        _atomic_json(output / "fold_manifest.json", _fold_payload(plan))
        _atomic_json(
            output / "feature_contract.json",
            {
                "panel_sha256": plan.panel_sha256,
                "config_sha256": plan.config_sha256,
                "source_sha256": plan.source_sha256,
                "plan_sha256": plan.plan_sha256,
                "features": list(plan.feature_columns),
                "targets": settings.targets,
                "excluded_features": list(settings.excluded_features),
            },
        )
        pd.DataFrame(job.to_dict() for job in plan.jobs).to_csv(
            output / "training_jobs.csv", index=False
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/training.yaml")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    report = run_preflight(
        load_training_config(args.config),
        write_reports=not args.no_write,
    )
    print(json.dumps(report, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
