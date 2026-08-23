"""Minimal authenticated Sharadar bulk-download adapter for immutable raw inputs."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen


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


class SharadarClient:
    """Download a declared table without logging or serializing the API key."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.sharadar.com/v1.0/data",
        timeout_seconds: int = 120,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A non-empty Sharadar API key is required")
        self._api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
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
    ) -> dict[str, str | int]:
        destination = Path(destination)
        if not _SAFE_FILE.fullmatch(destination.name.lower()):
            raise ValueError("Destination filename contains unsafe characters")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".partial")
        request = Request(
            self.bulk_url(table, years=years),
            headers={"User-Agent": "QuantAI-V2 research data client"},
        )
        digest = hashlib.sha256()
        size = 0
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response, temporary.open(
                "wb"
            ) as handle:
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    handle.write(chunk)
                    size += len(chunk)
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return {
            "path": str(destination),
            "bytes": size,
            "sha256": digest.hexdigest(),
            "table": table.lower(),
            "years": years,
        }

