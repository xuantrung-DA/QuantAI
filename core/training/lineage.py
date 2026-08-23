"""Stable hashes and artifact lineage for reproducible training jobs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_snapshot_sha256(project_root: Path) -> str:
    """Hash executable training source without mutable approval/runtime outputs."""
    # Evaluation, API, frontend and documentation edits must not invalidate an
    # already-running model lineage. Only code imported by the fit/OOF path is
    # included in this snapshot.
    training_roots = (
        project_root / "core" / "training",
        project_root / "core" / "validation",
        project_root / "core" / "predictions",
    )
    paths = [
        path for root in training_roots for path in root.rglob("*.py")
    ]
    paths.extend(
        project_root / relative
        for relative in ("core/config.py", "core/datasets.py")
        if (project_root / relative).exists()
    )
    paths.extend(
        path
        for path in (project_root / "requirements.txt",)
        if path.exists()
    )
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(project_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def deterministic_run_id(
    *,
    panel_sha256: str,
    config_sha256: str,
    source_sha256: str,
    model_name: str,
    objective: str,
    horizon: int,
    time_fold_id: str,
    asset_fold_id: str,
    seed: int,
) -> str:
    digest = canonical_sha256(
        {
            "panel_sha256": panel_sha256,
            "config_sha256": config_sha256,
            "source_sha256": source_sha256,
            "model": model_name,
            "objective": objective,
            "horizon": horizon,
            "time_fold": time_fold_id,
            "asset_fold": asset_fold_id,
            "seed": seed,
        }
    )
    return f"{model_name}-{objective}-h{horizon}-{digest[:16]}"


@dataclass(frozen=True)
class ArtifactManifest:
    """Lineage written next to every future model/OOF artifact."""

    run_id: str
    artifact_kind: str
    created_at_utc: str
    panel_sha256: str
    config_sha256: str
    source_sha256: str
    feature_contract_sha256: str
    model_name: str
    objective: str
    horizon: int
    time_fold_id: str
    asset_fold_id: str
    seed: int
    trained_until: str
    artifact_sha256: str
    metrics: dict[str, float]

    @classmethod
    def create(cls, **values: Any) -> "ArtifactManifest":
        values.setdefault("created_at_utc", datetime.now(timezone.utc).isoformat())
        manifest = cls(**values)
        manifest.validate()
        return manifest

    def validate(self) -> None:
        for field in (
            "panel_sha256",
            "config_sha256",
            "source_sha256",
            "feature_contract_sha256",
            "artifact_sha256",
        ):
            value = getattr(self, field)
            if len(value) != 64:
                raise ValueError(f"{field} must be a SHA-256 hex digest")
        if not self.run_id or not self.model_name or self.horizon < 1:
            raise ValueError("Artifact identity is incomplete")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
