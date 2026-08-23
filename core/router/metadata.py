"""Point-in-time asset metadata used for peer selection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class AssetMetadata:
    symbol: str
    valid_from: pd.Timestamp
    valid_to: pd.Timestamp | None
    asset_class: str
    sector: str
    industry: str
    region: str
    exchange: str
    market_cap_tier: str
    benchmark: str

    def active_on(self, as_of: pd.Timestamp) -> bool:
        return self.valid_from <= as_of and (self.valid_to is None or as_of <= self.valid_to)


class PointInTimeMetadataStore:
    def __init__(self, records: tuple[AssetMetadata, ...]) -> None:
        if not records:
            raise ValueError("Metadata store requires at least one record")
        grouped: dict[str, list[AssetMetadata]] = {}
        for record in records:
            grouped.setdefault(record.symbol, []).append(record)
        for symbol, versions in grouped.items():
            versions.sort(key=lambda value: value.valid_from)
            for index, version in enumerate(versions):
                if version.valid_to is not None and version.valid_to < version.valid_from:
                    raise ValueError(f"Invalid metadata interval for {symbol}")
                if index:
                    previous = versions[index - 1]
                    if previous.valid_to is None or version.valid_from <= previous.valid_to:
                        raise ValueError(f"Overlapping metadata intervals for {symbol}")
        self._records = tuple(records)
        self._grouped = {key: tuple(value) for key, value in grouped.items()}

    @classmethod
    def from_yaml(cls, path: str | Path = "config/universe.yaml") -> "PointInTimeMetadataStore":
        config_path = resolve_path(path)
        with config_path.open(encoding="utf-8") as handle:
            payload: dict[str, Any] = yaml.safe_load(handle) or {}
        raw_assets = payload.get("assets")
        if not isinstance(raw_assets, list) or not raw_assets:
            raise ValueError(f"Expected a non-empty assets list in {config_path}")
        records = tuple(
            AssetMetadata(
                symbol=str(raw["symbol"]).upper(),
                valid_from=pd.Timestamp(raw["valid_from"]),
                valid_to=pd.Timestamp(raw["valid_to"]) if raw.get("valid_to") else None,
                asset_class=str(raw["asset_class"]),
                sector=str(raw["sector"]),
                industry=str(raw.get("industry", raw["sector"])),
                region=str(raw["region"]),
                exchange=str(raw["exchange"]),
                market_cap_tier=str(raw.get("market_cap_tier", "not_applicable")),
                benchmark=str(raw.get("benchmark", "SPY")).upper(),
            )
            for raw in raw_assets
        )
        return cls(records)

    def get(self, symbol: str, as_of: pd.Timestamp) -> AssetMetadata:
        matches = [record for record in self._grouped.get(symbol.upper(), ()) if record.active_on(as_of)]
        if not matches:
            raise KeyError(f"No point-in-time metadata for {symbol} at {as_of.date()}")
        if len(matches) != 1:
            raise RuntimeError(f"Ambiguous point-in-time metadata for {symbol}")
        return matches[0]

    def active(self, as_of: pd.Timestamp) -> tuple[AssetMetadata, ...]:
        return tuple(
            sorted(
                (record for record in self._records if record.active_on(as_of)),
                key=lambda value: value.symbol,
            )
        )

    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(self._grouped))
