"""Aggregate completed fold artifacts into a reviewable stage report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from core.training.artifacts import ArtifactStore
from core.training.plan import TrainingJob, TrainingPlan


LOWER_IS_BETTER = {"mae", "huber", "log_loss", "brier", "calibration_ece"}


def build_stage_report(
    *,
    stage: str,
    plan: TrainingPlan,
    jobs: tuple[TrainingJob, ...],
    artifact_store: ArtifactStore,
    output_root: Path,
) -> dict[str, Any]:
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for job in jobs:
        path = artifact_store.job_path(plan, job.run_id) / "manifest.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing completed manifest: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        groups.setdefault((job.model_name, job.objective, job.horizon), []).append(manifest)

    summaries = []
    for (model, objective, horizon), manifests in sorted(groups.items()):
        metric_names = sorted(set.intersection(*(set(value["metrics"]) for value in manifests)))
        metrics = {
            name: float(np.mean([value["metrics"][name] for value in manifests]))
            for name in metric_names
        }
        baseline_names = sorted(
            set.intersection(*(set(value["baseline_metrics"]) for value in manifests))
        )
        baselines = {
            name: float(np.mean([value["baseline_metrics"][name] for value in manifests]))
            for name in baseline_names
        }
        comparisons = {}
        for name in sorted(set(metrics) & set(baselines)):
            improvement = (
                baselines[name] - metrics[name]
                if name in LOWER_IS_BETTER
                else metrics[name] - baselines[name]
            )
            comparisons[name] = {
                "improvement": float(improvement),
                "beats_baseline": bool(improvement > 0),
            }
        summaries.append(
            {
                "model": model,
                "objective": objective,
                "horizon": horizon,
                "fold_jobs": len(manifests),
                "metrics": metrics,
                "baseline_metrics": baselines,
                "comparison": comparisons,
            }
        )
    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "plan_sha256": plan.plan_sha256,
        "jobs": len(jobs),
        "auto_promoted": False,
        "results": summaries,
    }
    destination = output_root / plan.plan_sha256[:16] / f"{stage}_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)
    return report
