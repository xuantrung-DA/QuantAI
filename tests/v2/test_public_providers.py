from pathlib import Path

import pytest

from core.v2.data.providers.cboe import CboeVixClient
from core.v2.data.providers.sec import SecEdgarClient, assert_sec_json_valid
from core.v2.data.download_gate import load_download_authorization


AUTHORIZATION = load_download_authorization(
    Path(__file__).resolve().parents[2]
    / "config"
    / "v2"
    / "data_download_authorization.yaml"
)


def test_sec_client_requires_contact_and_normalizes_cik() -> None:
    with pytest.raises(ValueError, match="contact email"):
        SecEdgarClient("QuantAI")
    client = SecEdgarClient("QuantAI research contact test@example.com")
    assert client.normalize_cik(320193) == "0000320193"
    assert client.submissions_url(320193).endswith("/submissions/CIK0000320193.json")
    assert client.companyfacts_url("320193").endswith(
        "/api/xbrl/companyfacts/CIK0000320193.json"
    )


def test_sec_client_rejects_invalid_cik() -> None:
    client = SecEdgarClient("QuantAI research contact test@example.com")
    with pytest.raises(ValueError, match="CIK"):
        client.normalize_cik("AAPL")


def test_sec_client_rejects_unapproved_origin() -> None:
    with pytest.raises(ValueError, match="outside"):
        SecEdgarClient(
            "QuantAI research contact test@example.com",
            base_url="https://example.com",
        )


def test_sec_json_schema_is_table_specific() -> None:
    assert_sec_json_valid(
        {"cik": "320193", "name": "Apple Inc.", "filings": {}},
        "submissions",
    )
    with pytest.raises(ValueError, match="missing keys"):
        assert_sec_json_valid({"cik": "320193"}, "companyfacts")
    with pytest.raises(ValueError, match="Unsupported"):
        assert_sec_json_valid({}, "frames")


def test_public_clients_reject_unapproved_domains_before_network(tmp_path: Path) -> None:
    sec = SecEdgarClient("QuantAI research contact test@example.com")
    with pytest.raises(ValueError, match="outside"):
        sec.download_json(
            "https://example.com/data.json",
            tmp_path / "sec.json",
            table="submissions",
            authorization=AUTHORIZATION,
        )
    with pytest.raises(ValueError, match="outside"):
        CboeVixClient().download_csv(
            tmp_path / "vix.csv",
            url="https://example.com/vix.csv",
            authorization=AUTHORIZATION,
        )


def test_public_clients_fail_closed_before_network(tmp_path: Path) -> None:
    sec = SecEdgarClient("QuantAI research contact test@example.com")
    with pytest.raises(RuntimeError, match="network access locked"):
        sec.download_json(
            sec.submissions_url(320193),
            tmp_path / "sec.json",
            table="submissions",
            authorization=AUTHORIZATION,
            execute_requested=True,
        )
