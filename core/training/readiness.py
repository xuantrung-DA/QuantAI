"""No-fit end-to-end readiness audit for the locked tree pilot."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.training.artifacts import ArtifactStore
from core.training.context import load_training_panel, prepare_training_plan
from core.training.contracts import TrainingOutput
from core.training.data import build_training_request, materialize_fold_data
from core.training.ledger import JobLedger
from core.training.oof import TreeOOFAssembler
from core.training.preflight import run_preflight
from core.training.reporting import build_stage_report
from core.training.runner import select_stage_jobs
from core.training.tree import TreeExpertTrainer
from core.training.types import load_training_authorization, load_training_config


def _fake_output(request, fold_data) -> TrainingOutput:
    test = fold_data.test
    if request.objective == "regression":
        realized = test[request.target_columns[0]].astype(float).to_numpy()
        predictions = pd.DataFrame(
            {
                "as_of": test["date"].to_numpy(),
                "symbol": test["symbol"].to_numpy(),
                "expected_return": np.zeros(len(test)),
                "predicted_std": np.full(len(test), 0.01),
                "realized_return": realized,
            }
        )
    else:
        realized = test[request.target_columns[0]].astype(int).to_numpy()
        prior = float(fold_data.train[request.target_columns[0]].mean())
        predictions = pd.DataFrame(
            {
                "as_of": test["date"].to_numpy(),
                "symbol": test["symbol"].to_numpy(),
                "probability_up": np.full(len(test), prior),
                "realized_up": realized,
            }
        )
    predictions["inference_latency_ms"] = 0.0
    predictions["compute_cost"] = request.relative_compute_units
    predictions["run_id"] = request.run_id
    predictions["model_id"] = request.model_name
    predictions["horizon"] = request.horizon
    predictions["time_fold_id"] = request.time_fold_id
    predictions["asset_fold_id"] = request.asset_fold_id
    return TrainingOutput(
        run_id=request.run_id,
        model={"fake_no_fit": True},
        calibrator=None,
        uncertainty=None,
        metrics={"fake": 0.0},
        baseline_metrics={"fake": 0.0},
        predictions=predictions,
        best_iteration=None,
        model_format="joblib",
    )


def run_tree_readiness(write_report: bool = True) -> dict[str, Any]:
    settings = load_training_config()
    authorization = load_training_authorization(settings.authorization_path)
    preflight = run_preflight(settings, write_reports=write_report)
    plan = prepare_training_plan(settings)
    jobs = select_stage_jobs(plan, "tree_pilot", settings)
    failures = list(preflight["failures"])
    warnings = list(preflight["warnings"])
    checks: dict[str, Any] = {
        "preflight_passed": not preflight["failures"],
        "authorization_locked": not authorization.enabled,
        "pilot_job_count": len(jobs),
        "model_factories": {},
        "materialized_jobs": 0,
        "fake_artifact_roundtrip": False,
        "fake_oof_partitions": 0,
        "fake_oof_rows": 0,
        "fake_stage_report_groups": 0,
    }
    if authorization.enabled:
        failures.append("Authorization must remain locked during readiness audit")
    if len(jobs) != 12:
        failures.append(f"Expected 12 tree pilot jobs, found {len(jobs)}")

    panel = load_training_panel(settings, plan)
    requests = []
    fold_data_by_run = {}
    for job in jobs:
        request = build_training_request(job, plan, settings)
        fold_data = materialize_fold_data(panel, request)
        requests.append(request)
        fold_data_by_run[job.run_id] = fold_data
    checks["materialized_jobs"] = len(requests)
    checks["partition_rows"] = {
        "train": sorted({len(value.train) for value in fold_data_by_run.values()}),
        "early_stopping_train": sorted(
            {len(value.early_stopping_train) for value in fold_data_by_run.values()}
        ),
        "early_stopping": sorted(
            {len(value.early_stopping) for value in fold_data_by_run.values()}
        ),
        "validation": sorted({len(value.validation) for value in fold_data_by_run.values()}),
        "test": sorted({len(value.test) for value in fold_data_by_run.values()}),
    }

    trainer = TreeExpertTrainer(settings)
    for request in requests:
        model = trainer._build_model(request)
        checks["model_factories"][f"{request.model_name}:{request.objective}"] = type(model).__name__

    with tempfile.TemporaryDirectory(prefix="quantai-readiness-") as temporary_name:
        temporary = Path(temporary_name)
        artifact_store = ArtifactStore(temporary / "artifacts")
        ledger = JobLedger(temporary / "job_ledger.sqlite")
        try:
            ledger.register(jobs, plan.plan_sha256, "tree_pilot")
            for job, request in zip(jobs, requests, strict=True):
                ledger.begin(job.run_id)
                result = artifact_store.write_tree(
                    request,
                    _fake_output(request, fold_data_by_run[job.run_id]),
                    plan,
                )
                ledger.complete(job.run_id, str(result.artifact_sha256))
            if ledger.summary(jobs)["completed"] != len(jobs):
                failures.append("Fake job ledger did not reach complete state")
            assembler = TreeOOFAssembler(temporary / "oof")
            assembled = assembler.assemble(plan, jobs, artifact_store)
            finalized = assembler.finalize(plan, jobs)
            checks["fake_artifact_roundtrip"] = all(
                artifact_store.is_complete(plan, job.run_id) for job in jobs
            )
            checks["fake_oof_partitions"] = assembled["partitions"]
            checks["fake_oof_rows"] = finalized["rows"]
            stage_report = build_stage_report(
                stage="tree_pilot",
                plan=plan,
                jobs=jobs,
                artifact_store=artifact_store,
                output_root=temporary / "reports",
            )
            checks["fake_stage_report_groups"] = len(stage_report["results"])
        finally:
            ledger.close()
    if not checks["fake_artifact_roundtrip"]:
        failures.append("Fake artifact checksum/round-trip failed")
    if checks["fake_oof_partitions"] != 6 or checks["fake_oof_rows"] != 4536:
        failures.append("Fake OOF coverage did not match 6 partitions / 4536 rows")
    if checks["fake_stage_report_groups"] != 12:
        failures.append("Fake stage report did not contain 12 model/objective/horizon groups")

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "TRAIN_READY_LOCKED" if not failures else "BLOCKED",
        "scope": "tree_pilot",
        "training_invoked": False,
        "estimators_fit": 0,
        "plan_sha256": plan.plan_sha256,
        "source_sha256": plan.source_sha256,
        "config_sha256": plan.config_sha256,
        "panel_sha256": plan.panel_sha256,
        "approval_required": {
            "stage": "tree_pilot",
            "maximum_jobs": len(jobs),
            "approved_plan_sha256": plan.plan_sha256,
            "allow_final_holdout": False,
        },
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
    }
    if write_report:
        settings.report_root.mkdir(parents=True, exist_ok=True)
        path = settings.report_root / "train_readiness_report.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_tree_readiness(not args.no_write), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
