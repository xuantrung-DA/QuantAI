from dataclasses import replace
from pathlib import Path

import pytest

from core.v2.data.download_gate import (
    DataDownloadDisabledError,
    assert_download_authorized,
    load_download_authorization,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUTH_CONFIG = PROJECT_ROOT / "config" / "v2" / "data_download_authorization.yaml"


def test_checked_in_download_authorization_is_locked() -> None:
    authorization = load_download_authorization(AUTH_CONFIG)
    assert authorization.enabled is False
    assert authorization.maximum_requests == 0
    assert authorization.allow_bulk_download is False
    with pytest.raises(DataDownloadDisabledError, match="locked"):
        assert_download_authorized(
            authorization,
            source_network_enabled=True,
            execute_requested=True,
            stage="source_sample",
            provider="sec_edgar",
            table="submissions",
            requested_requests=1,
            requested_maximum_bytes=1_000_000,
        )


def test_download_gate_enforces_exact_provider_table_and_limits() -> None:
    locked = load_download_authorization(AUTH_CONFIG)
    approved = replace(
        locked,
        enabled=True,
        stage="source_sample",
        approval_reference="user-v2-source-sample-001",
        allowed_providers=("sec_edgar",),
        allowed_tables=("submissions",),
        maximum_requests=2,
        maximum_bytes_per_response=2_000_000,
    )
    assert_download_authorized(
        approved,
        source_network_enabled=True,
        execute_requested=True,
        stage="source_sample",
        provider="sec_edgar",
        table="submissions",
        requested_requests=1,
        requested_maximum_bytes=1_000_000,
    )
    with pytest.raises(DataDownloadDisabledError, match="Provider"):
        assert_download_authorized(
            approved,
            source_network_enabled=True,
            execute_requested=True,
            stage="source_sample",
            provider="sharadar",
            table="submissions",
            requested_requests=1,
            requested_maximum_bytes=1_000_000,
        )
    with pytest.raises(DataDownloadDisabledError, match="Request count"):
        assert_download_authorized(
            approved,
            source_network_enabled=True,
            execute_requested=True,
            stage="source_sample",
            provider="sec_edgar",
            table="submissions",
            requested_requests=3,
            requested_maximum_bytes=1_000_000,
        )
