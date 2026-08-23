"""Two-factor interlock for every V2 external data download entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class DataDownloadDisabledError(RuntimeError):
    """Raised before any request when the exact download scope is not approved."""


@dataclass(frozen=True)
class DataDownloadAuthorization:
    schema_version: int
    enabled: bool
    stage: str | None
    approval_reference: str | None
    allowed_providers: tuple[str, ...]
    allowed_tables: tuple[str, ...]
    maximum_requests: int
    maximum_bytes_per_response: int
    allow_bulk_download: bool

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "DataDownloadAuthorization":
        result = cls(
            schema_version=int(values.get("schema_version", 0)),
            enabled=bool(values.get("enabled", False)),
            stage=str(values["stage"]) if values.get("stage") else None,
            approval_reference=(
                str(values["approval_reference"])
                if values.get("approval_reference")
                else None
            ),
            allowed_providers=tuple(str(value) for value in values.get("allowed_providers", [])),
            allowed_tables=tuple(str(value) for value in values.get("allowed_tables", [])),
            maximum_requests=int(values.get("maximum_requests", 0)),
            maximum_bytes_per_response=int(values.get("maximum_bytes_per_response", 0)),
            allow_bulk_download=bool(values.get("allow_bulk_download", False)),
        )
        if result.schema_version != 1:
            raise ValueError("Unsupported data-download authorization schema")
        return result


def load_download_authorization(
    path: str | Path = "config/v2/data_download_authorization.yaml",
) -> DataDownloadAuthorization:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Download authorization root must be a mapping")
    return DataDownloadAuthorization.from_mapping(payload)


def assert_download_authorized(
    authorization: DataDownloadAuthorization,
    *,
    source_network_enabled: bool,
    execute_requested: bool,
    stage: str,
    provider: str,
    table: str,
    requested_requests: int,
    requested_maximum_bytes: int,
    bulk: bool = False,
) -> None:
    if not source_network_enabled:
        raise DataDownloadDisabledError("V2 source contract keeps network access locked")
    if not execute_requested:
        raise DataDownloadDisabledError("Execution flag missing; audit mode only")
    if not authorization.enabled:
        raise DataDownloadDisabledError("V2 data downloads are locked pending user review")
    if not authorization.approval_reference:
        raise DataDownloadDisabledError("Download approval_reference is required")
    if authorization.stage != stage:
        raise DataDownloadDisabledError("Download stage is outside the approved scope")
    if provider not in authorization.allowed_providers:
        raise DataDownloadDisabledError("Provider is outside the approved scope")
    if table not in authorization.allowed_tables:
        raise DataDownloadDisabledError("Table is outside the approved scope")
    if requested_requests < 1 or requested_requests > authorization.maximum_requests:
        raise DataDownloadDisabledError("Request count exceeds the approved maximum")
    if (
        requested_maximum_bytes < 1
        or requested_maximum_bytes > authorization.maximum_bytes_per_response
    ):
        raise DataDownloadDisabledError("Response size exceeds the approved maximum")
    if bulk and not authorization.allow_bulk_download:
        raise DataDownloadDisabledError("Bulk download is not authorized")
