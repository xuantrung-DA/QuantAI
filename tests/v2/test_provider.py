from pathlib import Path

import pytest

from core.v2.data.providers.sharadar import SharadarClient
from core.v2.data.download_gate import load_download_authorization


AUTHORIZATION = load_download_authorization(
    Path(__file__).resolve().parents[2]
    / "config"
    / "v2"
    / "data_download_authorization.yaml"
)


def test_sharadar_client_rejects_empty_secret() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        SharadarClient("  ")


def test_sharadar_client_rejects_uncontracted_origin() -> None:
    with pytest.raises(ValueError, match="outside"):
        SharadarClient("secret", base_url="https://example.com/data")


def test_sharadar_url_allows_only_contracted_tables_and_history() -> None:
    client = SharadarClient("secret")
    url = client.bulk_url("fundamentals", years="full")
    assert url.startswith("https://api.sharadar.com/v1.0/data/fundamentals?")
    assert "api_key=secret" in url
    with pytest.raises(ValueError, match="Unsupported"):
        client.bulk_url("analyst_consensus")
    with pytest.raises(ValueError, match="years"):
        client.bulk_url("stocks", years="all")


def test_sharadar_download_rejects_unsafe_destination_before_network(tmp_path: Path) -> None:
    client = SharadarClient("secret")
    with pytest.raises(ValueError, match="unsafe"):
        client.download_bulk(
            "stocks",
            tmp_path / "unsafe name.zip",
            authorization=AUTHORIZATION,
        )


def test_sharadar_download_fails_closed_before_network(tmp_path: Path) -> None:
    client = SharadarClient("secret")
    with pytest.raises(RuntimeError, match="network access locked"):
        client.download_bulk(
            "stocks",
            tmp_path / "stocks.zip",
            authorization=AUTHORIZATION,
            execute_requested=True,
        )
