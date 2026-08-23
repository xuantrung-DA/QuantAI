"""Pluggable audit sinks for routing and prediction lineage."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Protocol

from core.router.types import PredictionOutcome


class AuditSink(Protocol):
    def record(self, outcome: PredictionOutcome) -> None: ...


class NullAuditSink:
    def record(self, outcome: PredictionOutcome) -> None:
        del outcome


class InMemoryAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def record(self, outcome: PredictionOutcome) -> None:
        self.records.append(outcome.to_dict())


class JsonlAuditSink:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def record(self, outcome: PredictionOutcome) -> None:
        payload = outcome.to_dict()
        payload["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
        line = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
