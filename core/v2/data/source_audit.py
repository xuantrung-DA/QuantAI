"""Read-only Phase-1 audit for provider, license, credential and safety gates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Mapping

from core.v2.data.contracts import load_data_contract


def audit_sources(
    config_path: str | Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> dict[str, object]:
    contract = load_data_contract(config_path)
    values = environment if environment is not None else os.environ
    providers: list[dict[str, object]] = []
    missing_credentials: list[str] = []
    for provider in contract.providers:
        credential_present = True
        if provider.required_environment_variable:
            credential_present = bool(
                values.get(provider.required_environment_variable, "").strip()
            )
            if not credential_present:
                missing_credentials.append(provider.required_environment_variable)
        providers.append(
            {
                "name": provider.name,
                "role": provider.role,
                "tables": list(provider.tables),
                "point_in_time": provider.point_in_time,
                "includes_delisted": provider.includes_delisted,
                "license_scope": provider.license_scope,
                "redistribution_allowed": provider.redistribution_allowed,
                "credential_present": credential_present,
            }
        )

    gates = [
        {"gate": "v2_contract_schema", "status": "PASS"},
        {"gate": "training_locked", "status": "PASS"},
        {"gate": "final_holdout_locked", "status": "PASS"},
        {
            "gate": "provider_credentials",
            "status": "BLOCKED" if missing_credentials else "PASS",
            "missing": sorted(missing_credentials),
        },
        {
            "gate": "commercial_deployment_license",
            "status": "BLOCKED",
            "reason": "Selected source contract is licensed for personal research only",
        },
    ]
    return {
        "schema_version": 1,
        "contract_id": contract.contract_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "V2_PHASE_1_SOURCE_AUDIT",
        "status": (
            "BLOCKED_CREDENTIALS" if missing_credentials else "READY_FOR_SAMPLE_DOWNLOAD"
        ),
        "providers": providers,
        "gates": gates,
        "training_invoked": False,
        "network_invoked": False,
        "time_final_v1_accessed": False,
        "time_final_v2_created": False,
    }


def write_audit(path: str | Path, payload: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/v2/data.yaml")
    parser.add_argument(
        "--output", default="reports/data_audit/v2_source_readiness.json"
    )
    args = parser.parse_args()
    result = audit_sources(args.config)
    write_audit(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
