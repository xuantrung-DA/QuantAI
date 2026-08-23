"""Provider-table schema and severe data-quality gates for V2 sample ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


_TABLE_REQUIREMENTS: dict[str, tuple[set[str], tuple[str, ...]]] = {
    "stocks": (
        {"ticker", "date", "open", "high", "low", "close", "volume", "closeadj"},
        ("ticker", "date"),
    ),
    "fundamentals": (
        {"ticker", "dimension", "date", "reportperiod"},
        ("ticker", "dimension", "date", "reportperiod"),
    ),
    "actions": ({"ticker", "date", "action"}, ("ticker", "date", "action")),
    "events": ({"ticker", "date", "eventcodes"}, ("ticker", "date")),
    "sp500": ({"ticker", "date", "action"}, ("ticker", "date", "action")),
    "tickers": ({"ticker", "permaticker"}, ("ticker", "permaticker")),
    "vix_daily": ({"date", "close"}, ("date",)),
}


@dataclass(frozen=True)
class TableAudit:
    table: str
    rows: int
    columns: int
    duplicate_keys: int
    severe_errors: tuple[str, ...]
    warnings: tuple[str, ...]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    return normalized


def audit_table(frame: pd.DataFrame, table: str) -> TableAudit:
    normalized_table = table.lower()
    if normalized_table not in _TABLE_REQUIREMENTS:
        raise ValueError(f"No V2 schema contract for table {table!r}")
    required, key = _TABLE_REQUIREMENTS[normalized_table]
    data = _normalize_columns(frame)
    errors: list[str] = []
    warnings: list[str] = []
    missing = sorted(required - set(data.columns))
    if missing:
        errors.append(f"missing_columns:{','.join(missing)}")
        return TableAudit(
            table=normalized_table,
            rows=len(data),
            columns=len(data.columns),
            duplicate_keys=0,
            severe_errors=tuple(errors),
            warnings=(),
            status="FAIL",
        )

    duplicate_count = int(data.duplicated(list(key)).sum())
    if duplicate_count:
        errors.append("duplicate_primary_key")

    date_columns = [column for column in ("date", "reportperiod") if column in data]
    for column in date_columns:
        parsed = pd.to_datetime(data[column], errors="coerce")
        if parsed.isna().any():
            errors.append(f"invalid_date:{column}")

    if normalized_table == "stocks":
        numeric = data[["open", "high", "low", "close", "volume", "closeadj"]].apply(
            pd.to_numeric, errors="coerce"
        )
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            errors.append("non_finite_price_or_volume")
        if (numeric[["open", "high", "low", "close", "closeadj"]] <= 0).any().any():
            errors.append("non_positive_price")
        if (numeric["volume"] < 0).any():
            errors.append("negative_volume")
        if (numeric["high"] < numeric[["open", "close", "low"]].max(axis=1)).any():
            errors.append("impossible_high")
        if (numeric["low"] > numeric[["open", "close", "high"]].min(axis=1)).any():
            errors.append("impossible_low")

    if normalized_table == "fundamentals":
        dimension = data["dimension"].astype(str).str.upper()
        prohibited = sorted(set(dimension) & {"MRQ", "MRY", "MRT"})
        unknown = sorted(set(dimension) - {"ARQ", "ARY", "ART"})
        if prohibited:
            errors.append(f"restated_dimensions:{','.join(prohibited)}")
        if unknown:
            errors.append(f"unsupported_dimensions:{','.join(unknown)}")
        filing = pd.to_datetime(data["date"], errors="coerce")
        report = pd.to_datetime(data["reportperiod"], errors="coerce")
        if (report > filing).any():
            errors.append("report_period_after_filing")

    if data.empty:
        errors.append("empty_table")
    if len(data) < 5:
        warnings.append("sample_too_small_for_coverage_claim")
    return TableAudit(
        table=normalized_table,
        rows=len(data),
        columns=len(data.columns),
        duplicate_keys=duplicate_count,
        severe_errors=tuple(errors),
        warnings=tuple(warnings),
        status="PASS" if not errors else "FAIL",
    )


def assert_table_valid(frame: pd.DataFrame, table: str) -> TableAudit:
    audit = audit_table(frame, table)
    if audit.severe_errors:
        raise ValueError(f"{table} schema audit failed: {audit.severe_errors}")
    return audit
