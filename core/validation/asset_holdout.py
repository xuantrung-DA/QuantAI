"""Deterministic whole-asset/group holdout for cross-asset generalization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from collections.abc import Iterable, Mapping


@dataclass(frozen=True)
class AssetFold:
    fold_id: str
    train_symbols: tuple[str, ...]
    holdout_symbols: tuple[str, ...]
    holdout_groups: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.train_symbols or not self.holdout_symbols:
            raise ValueError("Asset fold train/holdout partitions must be non-empty")
        overlap = set(self.train_symbols) & set(self.holdout_symbols)
        if overlap:
            raise ValueError(f"Asset leakage detected: {sorted(overlap)}")


class AssetHoldoutSplitter:
    def __init__(self, n_splits: int = 5, seed: int = 42) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least two")
        self.n_splits = n_splits
        self.seed = seed

    def _rank(self, value: str) -> str:
        return hashlib.sha256(f"{self.seed}:{value}".encode()).hexdigest()

    def split(
        self,
        symbols: Iterable[str],
        groups: Mapping[str, str] | None = None,
    ) -> tuple[AssetFold, ...]:
        universe = tuple(sorted({str(value).upper() for value in symbols}))
        if len(universe) < self.n_splits:
            raise ValueError("Number of symbols must be >= n_splits")

        if groups is None:
            units = {symbol: (symbol,) for symbol in universe}
        else:
            normalized = {str(key).upper(): str(value) for key, value in groups.items()}
            missing = sorted(set(universe) - set(normalized))
            if missing:
                raise ValueError(f"Missing groups for symbols: {missing}")
            units: dict[str, tuple[str, ...]] = {}
            for group in sorted({normalized[symbol] for symbol in universe}):
                units[group] = tuple(symbol for symbol in universe if normalized[symbol] == group)
            if len(units) < self.n_splits:
                raise ValueError("Number of groups must be >= n_splits")

        buckets: list[list[str]] = [[] for _ in range(self.n_splits)]
        bucket_sizes = [0] * self.n_splits
        for unit in sorted(units, key=lambda value: (self._rank(value), value)):
            target = min(range(self.n_splits), key=lambda index: (bucket_sizes[index], index))
            buckets[target].append(unit)
            bucket_sizes[target] += len(units[unit])

        folds: list[AssetFold] = []
        for index, bucket in enumerate(buckets):
            held = tuple(sorted(symbol for unit in bucket for symbol in units[unit]))
            train = tuple(symbol for symbol in universe if symbol not in set(held))
            folds.append(
                AssetFold(
                    fold_id=f"asset_{index:03d}",
                    train_symbols=train,
                    holdout_symbols=held,
                    holdout_groups=tuple(sorted(bucket)) if groups is not None else (),
                )
            )
        return tuple(folds)
