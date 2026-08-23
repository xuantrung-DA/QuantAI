"""Typed, fail-closed configuration for the V2 data-source contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class DataContractError(ValueError):
    """Raised when a V2 source contract is incomplete or unsafe."""


@dataclass(frozen=True)
class ProviderContract:
    name: str
    role: str
    documentation_url: str
    required_environment_variable: str | None
    point_in_time: bool
    includes_delisted: bool
    redistribution_allowed: bool
    license_scope: str
    tables: tuple[str, ...]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ProviderContract":
        required = {"name", "role", "documentation_url", "license_scope", "tables"}
        missing = sorted(required - set(values))
        if missing:
            raise DataContractError(f"Provider is missing required fields: {missing}")
        tables = tuple(str(value) for value in values["tables"])
        if not tables:
            raise DataContractError("Every provider must declare at least one table")
        return cls(
            name=str(values["name"]),
            role=str(values["role"]),
            documentation_url=str(values["documentation_url"]),
            required_environment_variable=(
                str(values["required_environment_variable"])
                if values.get("required_environment_variable")
                else None
            ),
            point_in_time=bool(values.get("point_in_time", False)),
            includes_delisted=bool(values.get("includes_delisted", False)),
            redistribution_allowed=bool(values.get("redistribution_allowed", False)),
            license_scope=str(values["license_scope"]),
            tables=tables,
        )


@dataclass(frozen=True)
class DataContract:
    schema_version: int
    contract_id: str
    research_start: str
    research_end: str
    sealed_start: str
    sealed_end: str
    decision_time: str
    providers: tuple[ProviderContract, ...]
    training_enabled: bool
    final_holdout_access: bool

    def validate(self) -> None:
        if self.schema_version != 1:
            raise DataContractError("Unsupported V2 data schema version")
        if not self.contract_id.startswith("quantai_v2_"):
            raise DataContractError("V2 contract_id must start with 'quantai_v2_'")
        if self.research_end >= self.sealed_start:
            raise DataContractError("Research and sealed-final date ranges overlap")
        if self.training_enabled:
            raise DataContractError("Phase 0/1 data contract must keep training disabled")
        if self.final_holdout_access:
            raise DataContractError("Phase 0/1 must keep final-holdout access disabled")
        if not self.providers:
            raise DataContractError("At least one data provider is required")
        if not any(provider.point_in_time for provider in self.providers):
            raise DataContractError("At least one point-in-time provider is required")


def load_data_contract(path: str | Path) -> DataContract:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise DataContractError("Data contract root must be a mapping")
    period = payload.get("period", {})
    controls = payload.get("controls", {})
    contract = DataContract(
        schema_version=int(payload.get("schema_version", 0)),
        contract_id=str(payload.get("contract_id", "")),
        research_start=str(period.get("research_start", "")),
        research_end=str(period.get("research_end", "")),
        sealed_start=str(period.get("sealed_start", "")),
        sealed_end=str(period.get("sealed_end", "")),
        decision_time=str(payload.get("decision_time", "")),
        providers=tuple(
            ProviderContract.from_mapping(provider)
            for provider in payload.get("providers", [])
        ),
        training_enabled=bool(controls.get("training_enabled", False)),
        final_holdout_access=bool(controls.get("final_holdout_access", False)),
    )
    contract.validate()
    return contract

