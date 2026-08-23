"""Typed configuration and fold contracts for Phase-3 validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from core.config import resolve_path


@dataclass(frozen=True)
class TimeFold:
    fold_id: str
    train_dates: tuple[pd.Timestamp, ...]
    validation_dates: tuple[pd.Timestamp, ...]
    test_dates: tuple[pd.Timestamp, ...]
    purge_horizon: int
    embargo_days: int

    def __post_init__(self) -> None:
        if not self.fold_id:
            raise ValueError("fold_id must not be empty")
        if not self.train_dates or not self.validation_dates or not self.test_dates:
            raise ValueError("Every time-fold partition must be non-empty")
        if self.purge_horizon < 1 or self.embargo_days < 0:
            raise ValueError("Invalid purge/embargo values")
        partitions = (self.train_dates, self.validation_dates, self.test_dates)
        if any(tuple(sorted(set(values))) != values for values in partitions):
            raise ValueError("Fold dates must be unique and sorted")
        if not self.train_dates[-1] < self.validation_dates[0] < self.test_dates[0]:
            raise ValueError("Fold partitions are not chronological")
        if set(self.train_dates) & set(self.validation_dates):
            raise ValueError("Train and validation dates overlap")
        if set(self.train_dates) & set(self.test_dates):
            raise ValueError("Train and test dates overlap")
        if set(self.validation_dates) & set(self.test_dates):
            raise ValueError("Validation and test dates overlap")

    def to_dict(self) -> dict[str, Any]:
        def bounds(values: tuple[pd.Timestamp, ...]) -> dict[str, Any]:
            return {
                "start": values[0].isoformat(),
                "end": values[-1].isoformat(),
                "observations": len(values),
            }

        return {
            "fold_id": self.fold_id,
            "train": bounds(self.train_dates),
            "validation": bounds(self.validation_dates),
            "test": bounds(self.test_dates),
            "purge_horizon": self.purge_horizon,
            "embargo_days": self.embargo_days,
        }


@dataclass(frozen=True)
class ValidationSettings:
    minimum_train_days: int
    validation_days: int
    test_days: int
    step_days: int
    embargo_days: int
    purge_horizon: int
    expanding: bool
    maximum_train_days: int | None
    asset_folds: int
    asset_seed: int

    def __post_init__(self) -> None:
        positive = (
            self.minimum_train_days,
            self.validation_days,
            self.test_days,
            self.step_days,
            self.purge_horizon,
            self.asset_folds,
        )
        if any(value < 1 for value in positive) or self.embargo_days < 0:
            raise ValueError("Validation sizes must be positive; embargo may be zero")
        if self.maximum_train_days is not None:
            if self.maximum_train_days < self.minimum_train_days:
                raise ValueError("maximum_train_days must be >= minimum_train_days")
            if self.expanding:
                raise ValueError("maximum_train_days is only valid for rolling windows")


def load_validation_config(
    path: str | Path = "config/validation.yaml",
) -> ValidationSettings:
    config_path = resolve_path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}
    time = raw.get("time_split", {})
    asset = raw.get("asset_holdout", {})
    maximum = time.get("maximum_train_days")
    return ValidationSettings(
        minimum_train_days=int(time["minimum_train_days"]),
        validation_days=int(time["validation_days"]),
        test_days=int(time["test_days"]),
        step_days=int(time["step_days"]),
        embargo_days=int(time.get("embargo_days", 0)),
        purge_horizon=int(time["purge_horizon"]),
        expanding=bool(time.get("expanding", True)),
        maximum_train_days=int(maximum) if maximum is not None else None,
        asset_folds=int(asset.get("folds", 5)),
        asset_seed=int(asset.get("seed", 42)),
    )
