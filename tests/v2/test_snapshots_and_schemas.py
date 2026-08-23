from pathlib import Path

import pandas as pd
import pytest

from core.v2.data.schemas import assert_table_valid, audit_table
from core.v2.data.snapshots import SnapshotManifest, redact_url, write_manifest


def test_snapshot_manifest_redacts_credentials_and_is_checksum_addressed(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "sample.csv"
    raw.write_bytes(b"ticker,date\nAAPL,2024-01-02\n")
    source = "https://example.test/data?api_key=super-secret&years=5"
    manifest = SnapshotManifest.from_file(
        raw,
        provider="test",
        table="sample",
        source_url=source,
        license_scope="test_only",
        redistribution_allowed=False,
        rows=1,
    )
    assert manifest.source_url == "https://example.test/data?years=5"
    assert len(manifest.sha256) == 64
    assert "super-secret" not in str(manifest.to_dict())
    output = tmp_path / "manifest.json"
    write_manifest(output, manifest)
    assert "super-secret" not in output.read_text(encoding="utf-8")
    assert redact_url(source) == manifest.source_url


def test_stock_schema_rejects_impossible_ohlcv() -> None:
    frame = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "date": ["2024-01-02"],
            "open": [10.0],
            "high": [9.0],
            "low": [8.0],
            "close": [11.0],
            "volume": [-1.0],
            "closeadj": [11.0],
        }
    )
    audit = audit_table(frame, "stocks")
    assert audit.status == "FAIL"
    assert "negative_volume" in audit.severe_errors
    assert "impossible_high" in audit.severe_errors


def test_fundamental_schema_allows_only_as_reported_dimensions() -> None:
    safe = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA"],
            "dimension": ["ARQ", "ART"],
            "date": ["2024-04-30", "2024-04-30"],
            "reportperiod": ["2024-03-31", "2024-03-31"],
        }
    )
    assert assert_table_valid(safe, "fundamentals").status == "PASS"
    unsafe = safe.copy()
    unsafe.loc[0, "dimension"] = "MRQ"
    with pytest.raises(ValueError, match="restated_dimensions"):
        assert_table_valid(unsafe, "fundamentals")


def test_fundamental_schema_rejects_report_period_after_filing() -> None:
    frame = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "dimension": ["ARQ"],
            "date": ["2024-04-01"],
            "reportperiod": ["2024-06-30"],
        }
    )
    assert "report_period_after_filing" in audit_table(frame, "fundamentals").severe_errors
