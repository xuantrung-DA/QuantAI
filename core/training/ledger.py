"""SQLite job ledger for idempotent sequential execution and recovery."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from core.training.plan import TrainingJob


class JobLedger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                run_id TEXT PRIMARY KEY,
                plan_sha256 TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                artifact_sha256 TEXT,
                error TEXT,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def close(self) -> None:
        self.connection.close()

    def register(self, jobs: tuple[TrainingJob, ...], plan_sha256: str, stage: str) -> None:
        now = self._now()
        with self.connection:
            for job in jobs:
                self.connection.execute(
                    """
                    INSERT OR IGNORE INTO jobs
                    (run_id, plan_sha256, stage, status, attempts, updated_at_utc)
                    VALUES (?, ?, ?, 'pending', 0, ?)
                    """,
                    (job.run_id, plan_sha256, stage, now),
                )
                row = self.connection.execute(
                    "SELECT plan_sha256, stage FROM jobs WHERE run_id = ?", (job.run_id,)
                ).fetchone()
                if row != (plan_sha256, stage):
                    raise ValueError(f"Ledger identity mismatch for {job.run_id}")

    def status(self, run_id: str) -> str | None:
        row = self.connection.execute(
            "SELECT status FROM jobs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return str(row[0]) if row else None

    def attempts(self, run_id: str) -> int:
        row = self.connection.execute(
            "SELECT attempts FROM jobs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return int(row[0]) if row else 0

    def begin(self, run_id: str) -> None:
        with self.connection:
            self.connection.execute(
                """
                UPDATE jobs SET status='running', attempts=attempts+1,
                error=NULL, updated_at_utc=? WHERE run_id=?
                """,
                (self._now(), run_id),
            )

    def complete(self, run_id: str, artifact_sha256: str) -> None:
        with self.connection:
            self.connection.execute(
                """
                UPDATE jobs SET status='completed', artifact_sha256=?, error=NULL,
                updated_at_utc=? WHERE run_id=?
                """,
                (artifact_sha256, self._now(), run_id),
            )

    def fail(self, run_id: str, error: str) -> None:
        with self.connection:
            self.connection.execute(
                """
                UPDATE jobs SET status='failed', error=?, updated_at_utc=? WHERE run_id=?
                """,
                (error[:4000], self._now(), run_id),
            )

    def summary(self, jobs: tuple[TrainingJob, ...]) -> dict[str, int]:
        counts = {"pending": 0, "running": 0, "completed": 0, "failed": 0}
        for job in jobs:
            state = self.status(job.run_id) or "pending"
            counts[state] = counts.get(state, 0) + 1
        return counts
