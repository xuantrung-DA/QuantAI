"""Purged, embargoed walk-forward splitting on unique trading dates."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from core.validation.types import TimeFold, ValidationSettings


class PurgedWalkForwardSplitter:
    """Create folds without allowing a label window to cross a later partition.

    `purge_horizon` and `embargo_days` are counts on the supplied trading-date
    index, not calendar days. The last `purge_horizon` candidate observations
    are removed from train and validation before their next partition.
    """

    def __init__(self, settings: ValidationSettings) -> None:
        self.settings = settings

    @staticmethod
    def normalize_dates(dates: Iterable[object]) -> tuple[pd.Timestamp, ...]:
        parsed = pd.to_datetime(pd.Index(list(dates)), errors="raise")
        if getattr(parsed, "tz", None) is not None:
            parsed = parsed.tz_localize(None)
        return tuple(pd.Timestamp(value) for value in sorted(parsed.unique()))

    def split(self, dates: Iterable[object]) -> tuple[TimeFold, ...]:
        values = self.normalize_dates(dates)
        cfg = self.settings
        folds: list[TimeFold] = []
        nominal_train_end = cfg.minimum_train_days

        while True:
            validation_start = nominal_train_end + cfg.embargo_days
            validation_end = validation_start + cfg.validation_days
            test_start = validation_end + cfg.embargo_days
            test_end = test_start + cfg.test_days
            if test_end > len(values):
                break

            train_end = nominal_train_end - cfg.purge_horizon
            validation_safe_end = validation_end - cfg.purge_horizon
            if train_end <= 0 or validation_safe_end <= validation_start:
                raise ValueError("Purge horizon leaves an empty fold partition")

            if cfg.expanding:
                train_start = 0
            else:
                window = cfg.maximum_train_days or cfg.minimum_train_days
                train_start = max(0, nominal_train_end - window)

            folds.append(
                TimeFold(
                    fold_id=f"time_{len(folds):03d}",
                    train_dates=values[train_start:train_end],
                    validation_dates=values[validation_start:validation_safe_end],
                    test_dates=values[test_start:test_end],
                    purge_horizon=cfg.purge_horizon,
                    embargo_days=cfg.embargo_days,
                )
            )
            nominal_train_end += cfg.step_days
        if not folds:
            required = (
                cfg.minimum_train_days
                + 2 * cfg.embargo_days
                + cfg.validation_days
                + cfg.test_days
            )
            raise ValueError(f"Not enough unique dates: got {len(values)}, need at least {required}")
        return tuple(folds)

    def anchored_final_fold(
        self,
        dates: Iterable[object],
        *,
        fold_id: str = "time_final",
    ) -> TimeFold:
        """Build a sealed fold whose test partition ends on the latest date.

        Forward stepping may leave a remainder shorter than one full step. That is
        appropriate for repeated research folds but not for a final holdout, which
        should cover the newest complete test window.
        """
        values = self.normalize_dates(dates)
        cfg = self.settings
        test_end = len(values)
        test_start = test_end - cfg.test_days
        validation_end = test_start - cfg.embargo_days
        validation_start = validation_end - cfg.validation_days
        validation_safe_end = validation_end - cfg.purge_horizon
        nominal_train_end = validation_start - cfg.embargo_days
        train_end = nominal_train_end - cfg.purge_horizon
        if train_end < cfg.minimum_train_days - cfg.purge_horizon:
            raise ValueError("Not enough dates for an anchored final fold")
        if cfg.expanding:
            train_start = 0
        else:
            window = cfg.maximum_train_days or cfg.minimum_train_days
            train_start = max(0, nominal_train_end - window)
        return TimeFold(
            fold_id=fold_id,
            train_dates=values[train_start:train_end],
            validation_dates=values[validation_start:validation_safe_end],
            test_dates=values[test_start:test_end],
            purge_horizon=cfg.purge_horizon,
            embargo_days=cfg.embargo_days,
        )

    @staticmethod
    def leakage_violations(fold: TimeFold, all_dates: Iterable[object]) -> tuple[str, ...]:
        """Audit label-window and embargo invariants against the master date index."""
        dates = PurgedWalkForwardSplitter.normalize_dates(all_dates)
        positions = {date: index for index, date in enumerate(dates)}
        violations: list[str] = []
        if positions[fold.train_dates[-1]] + fold.purge_horizon >= positions[fold.validation_dates[0]]:
            violations.append("train_label_crosses_validation")
        if positions[fold.validation_dates[-1]] + fold.purge_horizon >= positions[fold.test_dates[0]]:
            violations.append("validation_label_crosses_test")
        train_gap = positions[fold.validation_dates[0]] - positions[fold.train_dates[-1]] - 1
        validation_gap = positions[fold.test_dates[0]] - positions[fold.validation_dates[-1]] - 1
        required_gap = fold.purge_horizon + fold.embargo_days
        if train_gap < required_gap:
            violations.append("train_embargo_too_short")
        if validation_gap < required_gap:
            violations.append("validation_embargo_too_short")
        return tuple(violations)
