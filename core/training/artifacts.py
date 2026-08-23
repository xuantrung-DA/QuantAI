"""Atomic per-job artifacts and loadable tree-expert bundles."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from core.training.contracts import EvaluationResult, TrainingOutput, TrainingRequest
from core.training.lineage import ArtifactManifest, canonical_sha256, sha256_file
from core.training.plan import TrainingPlan


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def job_path(self, plan: TrainingPlan, run_id: str) -> Path:
        return self.root / plan.plan_sha256[:16] / run_id

    def is_complete(self, plan: TrainingPlan, run_id: str) -> bool:
        path = self.job_path(plan, run_id)
        required = (path / "bundle.joblib", path / "predictions.parquet", path / "manifest.json")
        if not all(value.exists() for value in required):
            return False
        try:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            return sha256_file(path / "bundle.joblib") == manifest["artifact_sha256"]
        except (KeyError, json.JSONDecodeError, OSError):
            return False

    def write_tree(
        self,
        request: TrainingRequest,
        output: TrainingOutput,
        plan: TrainingPlan,
    ) -> EvaluationResult:
        final = self.job_path(plan, request.run_id)
        final.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{request.run_id}-", dir=final.parent))
        try:
            bundle = {
                "model": output.model,
                "calibrator": output.calibrator,
                "uncertainty": output.uncertainty,
                "target_scaler": output.target_scaler,
                "features": request.feature_columns,
                "objective": request.objective,
                "horizon": request.horizon,
                "model_name": request.model_name,
                "trained_until": max(request.train_dates).isoformat(),
            }
            bundle_path = temporary / "bundle.joblib"
            joblib.dump(bundle, bundle_path, compress=3)
            prediction_path = temporary / "predictions.parquet"
            output.predictions.to_parquet(prediction_path, index=False, compression="zstd")
            artifact_sha = sha256_file(bundle_path)
            feature_sha = canonical_sha256(list(request.feature_columns))
            manifest = ArtifactManifest.create(
                run_id=request.run_id,
                artifact_kind="tree_fold_model",
                panel_sha256=plan.panel_sha256,
                config_sha256=plan.config_sha256,
                source_sha256=plan.source_sha256,
                feature_contract_sha256=feature_sha,
                model_name=request.model_name,
                objective=request.objective,
                horizon=request.horizon,
                time_fold_id=request.time_fold_id,
                asset_fold_id=request.asset_fold_id,
                seed=request.seed,
                trained_until=max(request.train_dates).isoformat(),
                artifact_sha256=artifact_sha,
                metrics=output.metrics,
            ).to_dict()
            manifest.update(
                {
                    "plan_sha256": plan.plan_sha256,
                    "baseline_metrics": output.baseline_metrics,
                    "best_iteration": output.best_iteration,
                    "diagnostics": output.diagnostics or {},
                    "serving_eligible": bool(
                        (output.diagnostics or {}).get("serving_eligible", False)
                    ),
                    "prediction_rows": len(output.predictions),
                    "libraries": {
                        name: metadata.version(name)
                        for name in ("numpy", "pandas", "scikit-learn", request.model_name)
                    },
                }
            )
            (temporary / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
            )
            if final.exists():
                if self.is_complete(plan, request.run_id):
                    shutil.rmtree(temporary)
                    return EvaluationResult(
                        run_id=request.run_id,
                        metrics=output.metrics,
                        prediction_rows=len(output.predictions),
                        artifact_path=final / "bundle.joblib",
                        prediction_path=final / "predictions.parquet",
                        artifact_sha256=artifact_sha,
                    )
                raise FileExistsError(f"Incomplete artifact directory exists: {final}")
            temporary.replace(final)
            return EvaluationResult(
                run_id=request.run_id,
                metrics=output.metrics,
                prediction_rows=len(output.predictions),
                artifact_path=final / "bundle.joblib",
                prediction_path=final / "predictions.parquet",
                artifact_sha256=artifact_sha,
            )
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)


def load_tree_bundle(path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(Path(path))
    required = {"model", "calibrator", "uncertainty", "features", "objective", "horizon"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ValueError("Invalid tree bundle")
    return bundle
