"""Minimal authenticated Sharadar bulk-download adapter for immutable raw inputs."""

from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from core.v2.data.download_gate import (
    DataDownloadAuthorization,
    assert_download_authorized,
)
from core.v2.data.snapshots import SnapshotManifest


_ALLOWED_TABLES = {
    "actions",
    "daily",
    "events",
    "fundamentals",
    "sp500",
    "stocks",
    "tickers",
}
_SAFE_FILE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ALLOWED_BASE_URL = "https://api.sharadar.com/v1.0/data"


class SharadarClient:
    """Download a declared table without logging or serializing the API key."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = _ALLOWED_BASE_URL,
        timeout_seconds: int = 120,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A non-empty Sharadar API key is required")
        normalized_base_url = base_url.rstrip("/")
        if normalized_base_url != _ALLOWED_BASE_URL:
            raise ValueError("Sharadar base_url is outside the contracted origin")
        self._api_key = api_key.strip()
        self.base_url = normalized_base_url
        self.timeout_seconds = timeout_seconds

    def bulk_url(self, table: str, *, years: str = "full") -> str:
        normalized = table.lower()
        if normalized not in _ALLOWED_TABLES:
            raise ValueError(f"Unsupported Sharadar table: {table!r}")
        if years not in {"5", "10", "full"}:
            raise ValueError("years must be one of: 5, 10, full")
        query = urlencode({"api_key": self._api_key, "years": years})
        return f"{self.base_url}/{normalized}?{query}"

    def download_bulk(
        self,
        table: str,
        destination: str | Path,
        *,
        years: str = "full",
        authorization: DataDownloadAuthorization,
        source_network_enabled: bool = False,
        execute_requested: bool = False,
        maximum_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> SnapshotManifest:
        destination = Path(destination)
        if not _SAFE_FILE.fullmatch(destination.name.lower()):
            raise ValueError("Destination filename contains unsafe characters")
        if destination.exists():
            raise FileExistsError(f"Immutable raw snapshot already exists: {destination}")
        normalized_table = table.lower()
        assert_download_authorized(
            authorization,
            source_network_enabled=source_network_enabled,
            execute_requested=execute_requested,
            stage="source_sample",
            provider="sharadar",
            table=normalized_table,
            requested_requests=1,
            requested_maximum_bytes=maximum_bytes,
            bulk=True,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        source_url = self.bulk_url(normalized_table, years=years)
        request = Request(
            source_url,
            headers={"User-Agent": "QuantAI-V2 research data client"},
        )
        size = 0
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response, temporary.open(
                "wb"
            ) as handle:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > maximum_bytes:
                        raise ValueError("Sharadar response exceeds configured maximum_bytes")
                    handle.write(chunk)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return SnapshotManifest.from_file(
            destination,
            provider="sharadar",
            table=normalized_table,
            source_url=source_url,
            license_scope="personal_research_only",
            redistribution_allowed=False,
        )
