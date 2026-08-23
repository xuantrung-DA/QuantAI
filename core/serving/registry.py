"""Checksum-verified registry that rejects pickle/joblib production artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.training.lineage import sha256_file


SAFE_FORMATS = {"xgboost_json", "lightgbm_text", "safetensors", "json", "npz"}


class ServingRegistryError(RuntimeError):
    pass


def load_registry(path: str | Path, *, required_status: str | None = None) -> dict[str, Any]:
    registry_path = Path(path)
    if not registry_path.exists():
        raise ServingRegistryError("No serving registry")
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ServingRegistryError("Unsupported serving registry schema")
    if payload.get("status") not in {"candidate", "active", "retired"}:
        raise ServingRegistryError("Serving registry has invalid status")
    if required_status is not None and payload.get("status") != required_status:
        raise ServingRegistryError(f"Serving registry is not {required_status}")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ServingRegistryError("Serving registry has no artifacts")
    for artifact in artifacts:
        if artifact.get("format") not in SAFE_FORMATS:
            raise ServingRegistryError(
                f"Unsafe serving format rejected: {artifact.get('format')}"
            )
        artifact_path = Path(str(artifact["path"]))
        if not artifact_path.exists():
            raise ServingRegistryError(f"Missing serving artifact: {artifact_path}")
        if sha256_file(artifact_path) != artifact.get("sha256"):
            raise ServingRegistryError(f"Serving checksum mismatch: {artifact_path}")
    return payload


def load_active_registry(path: str | Path) -> dict[str, Any]:
    return load_registry(path, required_status="active")
