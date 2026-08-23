"""Cboe VIX daily-history adapter for market-volatility context."""

from __future__ import annotations

from pathlib import Path
import re
from urllib.request import Request, urlopen

import pandas as pd

from core.v2.data.download_gate import (
    DataDownloadAuthorization,
    assert_download_authorized,
)
from core.v2.data.schemas import assert_table_valid
from core.v2.data.snapshots import SnapshotManifest


_SAFE_FILE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class CboeVixClient:
    DEFAULT_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"

    def __init__(self, *, timeout_seconds: int = 60) -> None:
        self.timeout_seconds = timeout_seconds

    def download_csv(
        self,
        destination: str | Path,
        *,
        url: str = DEFAULT_URL,
        authorization: DataDownloadAuthorization,
        source_network_enabled: bool = False,
        execute_requested: bool = False,
        maximum_bytes: int = 20 * 1024 * 1024,
    ) -> SnapshotManifest:
        output = Path(destination)
        if not _SAFE_FILE.fullmatch(output.name.lower()):
            raise ValueError("Destination filename contains unsafe characters")
        if not url.startswith("https://cdn.cboe.com/"):
            raise ValueError("Refusing to request a URL outside cdn.cboe.com")
        if output.exists():
            raise FileExistsError(f"Immutable raw snapshot already exists: {output}")
        assert_download_authorized(
            authorization,
            source_network_enabled=source_network_enabled,
            execute_requested=execute_requested,
            stage="source_sample",
            provider="cboe",
            table="vix_daily",
            requested_requests=1,
            requested_maximum_bytes=maximum_bytes,
        )
        request = Request(url, headers={"User-Agent": "QuantAI-V2 research data client"})
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".partial")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                content = response.read(maximum_bytes + 1)
            if len(content) > maximum_bytes:
                raise ValueError("Cboe response exceeds configured maximum_bytes")
            temporary.write_bytes(content)
            frame = pd.read_csv(temporary)
            frame.columns = [str(column).strip().lower() for column in frame.columns]
            assert_table_valid(frame, "vix_daily")
            temporary.replace(output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return SnapshotManifest.from_file(
            output,
            provider="cboe",
            table="vix_daily",
            source_url=url,
            license_scope="website_terms_apply",
            redistribution_allowed=False,
            rows=len(frame),
        )
