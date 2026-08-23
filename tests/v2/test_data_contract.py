from pathlib import Path

import pytest

from core.v2.data.contracts import DataContractError, load_data_contract
from core.v2.data.source_audit import audit_sources


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CONFIG = PROJECT_ROOT / "config" / "v2" / "data.yaml"


def test_phase1_contract_is_fail_closed() -> None:
    contract = load_data_contract(DATA_CONFIG)
    assert contract.contract_id == "quantai_v2_cross_sectional_alpha_001"
    assert contract.training_enabled is False
    assert contract.final_holdout_access is False
    assert contract.research_end < contract.sealed_start
    sharadar = next(provider for provider in contract.providers if provider.name == "sharadar")
    assert sharadar.point_in_time is True
    assert sharadar.includes_delisted is True
    assert sharadar.redistribution_allowed is False
    assert {"stocks", "fundamentals", "sp500", "actions"} <= set(sharadar.tables)


def test_source_audit_blocks_missing_secret_without_network() -> None:
    report = audit_sources(DATA_CONFIG, environment={})
    assert report["status"] == "BLOCKED_CREDENTIALS"
    assert report["training_invoked"] is False
    assert report["network_invoked"] is False
    assert report["time_final_v1_accessed"] is False
    assert report["time_final_v2_created"] is False
    credential_gate = next(
        gate for gate in report["gates"] if gate["gate"] == "provider_credentials"
    )
    assert credential_gate["missing"] == ["SEC_USER_AGENT", "SHARADAR_API_KEY"]


def test_source_audit_can_become_sample_ready_but_not_commercially_licensed() -> None:
    report = audit_sources(
        DATA_CONFIG,
        environment={
            "SHARADAR_API_KEY": "test-only",
            "SEC_USER_AGENT": "QuantAI test contact test@example.com",
        },
    )
    assert report["status"] == "READY_FOR_SAMPLE_DOWNLOAD"
    license_gate = next(
        gate
        for gate in report["gates"]
        if gate["gate"] == "commercial_deployment_license"
    )
    assert license_gate["status"] == "BLOCKED"


def test_contract_rejects_research_final_overlap(tmp_path: Path) -> None:
    payload = DATA_CONFIG.read_text(encoding="utf-8").replace(
        'research_end: "2023-12-29"', 'research_end: "2024-06-01"'
    )
    path = tmp_path / "unsafe.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(DataContractError, match="overlap"):
        load_data_contract(path)
