from __future__ import annotations

import pandas as pd
import pytest

from core.validation import AssetHoldoutSplitter, PurgedWalkForwardSplitter
from core.validation.types import ValidationSettings


def settings(**overrides: object) -> ValidationSettings:
    values = {
        "minimum_train_days": 40,
        "validation_days": 15,
        "test_days": 10,
        "step_days": 10,
        "embargo_days": 3,
        "purge_horizon": 5,
        "expanding": True,
        "maximum_train_days": None,
        "asset_folds": 3,
        "asset_seed": 11,
    }
    values.update(overrides)
    return ValidationSettings(**values)  # type: ignore[arg-type]


def test_purged_walk_forward_has_no_label_or_embargo_leakage() -> None:
    dates = pd.bdate_range("2020-01-01", periods=110)
    splitter = PurgedWalkForwardSplitter(settings())
    folds = splitter.split(dates)
    assert len(folds) > 1
    assert all(splitter.leakage_violations(fold, dates) == () for fold in folds)
    assert folds[1].train_dates[0] == folds[0].train_dates[0]


def test_rolling_walk_forward_respects_maximum_window() -> None:
    dates = pd.bdate_range("2020-01-01", periods=120)
    cfg = settings(expanding=False, maximum_train_days=40)
    folds = PurgedWalkForwardSplitter(cfg).split(dates)
    assert all(len(fold.train_dates) == 35 for fold in folds)
    assert folds[1].train_dates[0] > folds[0].train_dates[0]


def test_walk_forward_rejects_too_little_history() -> None:
    with pytest.raises(ValueError, match="Not enough"):
        PurgedWalkForwardSplitter(settings()).split(pd.bdate_range("2020-01-01", periods=50))


def test_asset_holdout_is_deterministic_and_has_no_symbol_overlap() -> None:
    symbols = [f"S{index}" for index in range(12)]
    splitter = AssetHoldoutSplitter(n_splits=3, seed=7)
    first = splitter.split(symbols)
    second = splitter.split(reversed(symbols))
    assert first == second
    assert set().union(*(set(fold.holdout_symbols) for fold in first)) == set(symbols)
    assert all(not (set(fold.train_symbols) & set(fold.holdout_symbols)) for fold in first)


def test_group_holdout_keeps_a_group_wholly_out_of_training() -> None:
    symbols = ("A", "B", "C", "D", "E", "F")
    groups = {"A": "tech", "B": "tech", "C": "rates", "D": "rates", "E": "energy", "F": "energy"}
    folds = AssetHoldoutSplitter(n_splits=3, seed=1).split(symbols, groups)
    for fold in folds:
        for group in fold.holdout_groups:
            members = {symbol for symbol, value in groups.items() if value == group}
            assert members <= set(fold.holdout_symbols)
            assert not members & set(fold.train_symbols)
