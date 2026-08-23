"""SEC EDGAR JSON adapter with mandatory contact-identifying User-Agent."""

from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from core.v2.data.download_gate import (
    DataDownloadAuthorization,
    assert_download_authorized,
)
from core.v2.data.snapshots import SnapshotManifest


_SAFE_FILE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ALLOWED_BASE_URL = "https://data.sec.gov"
_REQUIRED_JSON_KEYS = {
    "submissions": {"cik", "name", "filings"},
    "companyfacts": {"cik", "entityName", "facts"},
}


def assert_sec_json_valid(payload: object, table: str) -> None:
    if table not in _REQUIRED_JSON_KEYS:
        raise ValueError(f"Unsupported SEC table: {table!r}")
    if not isinstance(payload, dict):
        raise ValueError("SEC response root must be a JSON object")
    missing = sorted(_REQUIRED_JSON_KEYS[table] - set(payload))
    if missing:
        raise ValueError(f"SEC {table} response missing keys: {missing}")


class SecEdgarClient:
    def __init__(
        self,
        user_agent: str,
        *,
        base_url: str = _ALLOWED_BASE_URL,
        timeout_seconds: int = 60,
    ) -> None:
        normalized = user_agent.strip()
        if "@" not in normalized or len(normalized) < 10:
            raise ValueError("SEC_USER_AGENT must identify the app and a contact email")
        normalized_base_url = base_url.rstrip("/")
        if normalized_base_url != _ALLOWED_BASE_URL:
            raise ValueError("SEC base_url is outside the approved origin")
        self.user_agent = normalized
        self.base_url = normalized_base_url
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def normalize_cik(cik: str | int) -> str:
        value = str(cik).strip()
        if not value.isdigit() or len(value) > 10:
            raise ValueError("CIK must contain at most 10 digits")
        return value.zfill(10)

    def submissions_url(self, cik: str | int) -> str:
        return f"{self.base_url}/submissions/CIK{self.normalize_cik(cik)}.json"

    def companyfacts_url(self, cik: str | int) -> str:
        normalized = self.normalize_cik(cik)
        return f"{self.base_url}/api/xbrl/companyfacts/CIK{normalized}.json"

    def download_json(
        self,
        url: str,
        destination: str | Path,
        *,
        table: str,
        authorization: DataDownloadAuthorization,
        source_network_enabled: bool = False,
        execute_requested: bool = False,
        maximum_bytes: int = 50 * 1024 * 1024,
    ) -> SnapshotManifest:
        output = Path(destination)
        if table not in _REQUIRED_JSON_KEYS:
            raise ValueError(f"Unsupported SEC table: {table!r}")
        if not _SAFE_FILE.fullmatch(output.name.lower()):
            raise ValueError("Destination filename contains unsafe characters")
        if not url.startswith(f"{self.base_url}/"):
            raise ValueError("Refusing to request a URL outside data.sec.gov")
        if output.exists():
            raise FileExistsError(f"Immutable raw snapshot already exists: {output}")
        assert_download_authorized(
            authorization,
            source_network_enabled=source_network_enabled,
            execute_requested=execute_requested,
            stage="source_sample",
            provider="sec_edgar",
            table=table,
            requested_requests=1,
            requested_maximum_bytes=maximum_bytes,
        )
        request = Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".partial")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                content = response.read(maximum_bytes + 1)
            if len(content) > maximum_bytes:
                raise ValueError("SEC response exceeds configured maximum_bytes")
            payload = json.loads(content.decode("utf-8"))
            assert_sec_json_valid(payload, table)
            temporary.write_bytes(content)
            temporary.replace(output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return SnapshotManifest.from_file(
            output,
            provider="sec_edgar",
            table=table,
            source_url=url,
            license_scope="public_api_subject_to_sec_access_policy",
            redistribution_allowed=False,
        )
