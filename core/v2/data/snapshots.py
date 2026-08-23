"""Immutable raw-snapshot manifests with credential-safe source lineage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_SENSITIVE_QUERY_KEYS = {"api_key", "apikey", "key", "token", "access_token"}


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def redact_url(url: str) -> str:
    """Remove secret-like query parameters before persisting source lineage."""
    parts = urlsplit(url)
    safe_query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in _SENSITIVE_QUERY_KEYS
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(safe_query), parts.fragment)
    )


@dataclass(frozen=True)
class SnapshotManifest:
    schema_version: int
    provider: str
    table: str
    captured_at_utc: str
    source_url: str
    local_path: str
    bytes: int
    sha256: str
    license_scope: str
    redistribution_allowed: bool
    rows: int | None = None

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        provider: str,
        table: str,
        source_url: str,
        license_scope: str,
        redistribution_allowed: bool,
        rows: int | None = None,
    ) -> "SnapshotManifest":
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        manifest = cls(
            schema_version=1,
            provider=provider,
            table=table,
            captured_at_utc=datetime.now(timezone.utc).isoformat(),
            source_url=redact_url(source_url),
            local_path=str(file_path),
            bytes=file_path.stat().st_size,
            sha256=sha256_file(file_path),
            license_scope=license_scope,
            redistribution_allowed=redistribution_allowed,
            rows=rows,
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("Unsupported snapshot manifest schema")
        if not self.provider or not self.table or self.bytes < 1:
            raise ValueError("Snapshot identity or size is invalid")
        if len(self.sha256) != 64:
            raise ValueError("Snapshot checksum must be a SHA-256 digest")
        lowered = self.source_url.lower()
        if any(f"{key}=" in lowered for key in _SENSITIVE_QUERY_KEYS):
            raise ValueError("Snapshot manifest source_url contains a credential")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def write_manifest(path: str | Path, manifest: SnapshotManifest) -> None:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"Immutable snapshot manifest already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(output)
