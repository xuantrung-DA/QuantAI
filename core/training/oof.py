"""Pair objective-specific fold outputs into safe partitioned router OOF data."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from core.predictions.oof_store import OOFPredictionStore
from core.training.artifacts import ArtifactStore
from core.training.lineage import canonical_sha256
from core.training.plan import TrainingJob, TrainingPlan


class TreeOOFAssembler:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @staticmethod
    def _groups(jobs: tuple[TrainingJob, ...]) -> dict[tuple[str, int, str, str], dict[str, TrainingJob]]:
        grouped: dict[tuple[str, int, str, str], dict[str, TrainingJob]] = {}
        for job in jobs:
            if job.family != "tree":
                continue
            key = (job.model_name, job.horizon, job.time_fold_id, job.asset_fold_id)
            grouped.setdefault(key, {})[job.objective] = job
        return grouped

    def assemble(
        self,
        plan: TrainingPlan,
        jobs: tuple[TrainingJob, ...],
        artifact_store: ArtifactStore,
    ) -> dict[str, Any]:
        destination = self.root / plan.plan_sha256[:16] / "partitions"
        destination.mkdir(parents=True, exist_ok=True)
        rows = 0
        partitions: list[Path] = []
        for key, objectives in self._groups(jobs).items():
            if set(objectives) != {"regression", "binary"}:
                raise ValueError(f"Incomplete tree objective pair: {key}")
            regression = objectives["regression"]
            binary = objectives["binary"]
            regression_path = artifact_store.job_path(plan, regression.run_id)
            binary_path = artifact_store.job_path(plan, binary.run_id)
            if not artifact_store.is_complete(plan, regression.run_id) or not artifact_store.is_complete(
                plan, binary.run_id
            ):
                raise FileNotFoundError(f"Incomplete artifacts for OOF group: {key}")
            r = pd.read_parquet(regression_path / "predictions.parquet")
            b = pd.read_parquet(binary_path / "predictions.parquet")
            merged = r.merge(
                b[["as_of", "symbol", "probability_up", "realized_up", "inference_latency_ms", "compute_cost"]],
                on=["as_of", "symbol"],
                how="inner",
                validate="one_to_one",
                suffixes=("_regression", "_binary"),
            )
            if len(merged) != len(r) or len(merged) != len(b):
                raise ValueError(f"Regression/binary OOF key mismatch: {key}")
            regression_manifest = json.loads(
                (regression_path / "manifest.json").read_text(encoding="utf-8")
            )
            binary_manifest = json.loads(
                (binary_path / "manifest.json").read_text(encoding="utf-8")
            )
            asset_fold = next(fold for fold in plan.asset_folds if fold.fold_id == key[3])
            model_version = canonical_sha256(
                [regression_manifest["artifact_sha256"], binary_manifest["artifact_sha256"]]
            )[:16]
            frame = pd.DataFrame(
                {
                    "as_of": merged["as_of"],
                    "symbol": merged["symbol"],
                    "horizon": key[1],
                    "pseudo_age": pd.Series([pd.NA] * len(merged), dtype="Int64"),
                    "model_id": key[0],
                    "model_version": model_version,
                    "trained_until": max(
                        regression_manifest["trained_until"],
                        binary_manifest["trained_until"],
                    ),
                    "time_fold_id": key[2],
                    "asset_fold_id": key[3],
                    "expected_return": merged["expected_return"],
                    "probability_up": merged["probability_up"],
                    "predicted_std": merged["predicted_std"],
                    "realized_return": merged["realized_return"],
                    "realized_up": merged["realized_up"],
                    "inference_latency_ms": (
                        merged["inference_latency_ms_regression"]
                        + merged["inference_latency_ms_binary"]
                    ),
                    "compute_cost": (
                        merged["compute_cost_regression"] + merged["compute_cost_binary"]
                    ),
                    "feature_version": plan.config_sha256[:16],
                    "data_version": plan.panel_sha256[:16],
                    "training_universe_hash": OOFPredictionStore.training_universe_hash(
                        asset_fold.train_symbols
                    ),
                }
            )
            frame = OOFPredictionStore.compute_losses(frame)
            validated = OOFPredictionStore.validate(frame)
            name = f"{key[0]}-h{key[1]}-{key[2]}-{key[3]}.parquet"
            path = destination / name
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.stem}-", suffix=".parquet", dir=destination, delete=False
            ) as handle:
                temporary = Path(handle.name)
            try:
                validated.to_parquet(temporary, index=False, compression="zstd")
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            partitions.append(path)
            rows += len(validated)
        expected = len(self._groups(jobs))
        if len(partitions) != expected:
            raise AssertionError("OOF partition coverage is incomplete")
        return {"partitions": len(partitions), "rows": rows, "paths": [str(p) for p in partitions]}

    def finalize(self, plan: TrainingPlan, expected_jobs: tuple[TrainingJob, ...]) -> dict[str, Any]:
        partition_root = self.root / plan.plan_sha256[:16] / "partitions"
        expected_groups = self._groups(expected_jobs)
        paths = [
            partition_root / f"{model}-h{horizon}-{time_fold}-{asset_fold}.parquet"
            for model, horizon, time_fold, asset_fold in expected_groups
        ]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing OOF partitions: {missing[:10]}")
        combined = pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True)
        store = OOFPredictionStore(self.root / plan.plan_sha256[:16] / "expert_oof.parquet")
        manifest = store.write(combined, append=False)
        manifest["plan_sha256"] = plan.plan_sha256
        store.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
