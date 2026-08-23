"""Adapters from the shared panel to tabular and sequence prediction models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_feature_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def chronological_slice(
    panel: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    result = panel
    if start is not None:
        result = result.loc[result["date"] >= pd.Timestamp(start)]
    if end is not None:
        result = result.loc[result["date"] <= pd.Timestamp(end)]
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)


def build_tabular_dataset(
    panel: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return tree-model inputs without global imputation or scaling.

    XGBoost and LightGBM handle missing numerical values natively. The returned
    metadata keeps dates/symbols out of the feature matrix while making
    walk-forward evaluation and prediction joins unambiguous.
    """
    missing = set(feature_columns).difference(panel.columns)
    if missing:
        raise KeyError(f"Missing requested features: {sorted(missing)}")
    if target_column not in panel:
        raise KeyError(f"Missing target column: {target_column}")
    valid = panel[target_column].notna()
    subset = panel.loc[valid]
    return (
        subset.loc[:, list(feature_columns)].astype("float32"),
        subset[target_column].astype("float32"),
        subset[["date", "symbol"]].reset_index(drop=True),
    )


class TrainOnlyStandardizer:
    """NaN-aware standardizer that must be fit on a training window only."""

    def __init__(self, clip: float | None = 10.0) -> None:
        self.clip = clip
        self.columns: list[str] = []
        self.mean_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(self, frame: pd.DataFrame, columns: Sequence[str]) -> "TrainOnlyStandardizer":
        self.columns = list(columns)
        numeric = frame[self.columns].astype(float)
        self.mean_ = numeric.mean()
        scale = numeric.std(ddof=0).replace(0.0, 1.0)
        self.scale_ = scale.fillna(1.0)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("TrainOnlyStandardizer must be fit before transform")
        result = frame.copy()
        scaled = (result[self.columns].astype(float) - self.mean_) / self.scale_
        if self.clip is not None:
            scaled = scaled.clip(-self.clip, self.clip)
        result[self.columns] = scaled.astype("float32")
        return result

    def state_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("TrainOnlyStandardizer has not been fit")
        return {
            "columns": self.columns,
            "mean": self.mean_.to_dict(),
            "scale": self.scale_.to_dict(),
            "clip": self.clip,
        }


class PanelSequenceDataset(Dataset[dict[str, Any]]):
    """Causal rolling windows for TCN/LSTM/Transformer models.

    The panel should already be transformed by a scaler fit only on the training
    split. Missing values are returned both as a mask and as zero-filled inputs;
    zero therefore represents the training mean after standardization.
    """

    def __init__(
        self,
        panel: pd.DataFrame,
        feature_columns: Sequence[str],
        target_column: str,
        sequence_length: int = 60,
        stride: int = 1,
    ) -> None:
        if sequence_length < 2 or stride < 1:
            raise ValueError("sequence_length must be >= 2 and stride must be >= 1")
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.sequence_length = sequence_length
        self.groups: dict[str, dict[str, Any]] = {}
        self.samples: list[tuple[str, int]] = []

        required = {"date", "symbol", target_column, *self.feature_columns}
        missing = required.difference(panel.columns)
        if missing:
            raise KeyError(f"PanelSequenceDataset missing columns: {sorted(missing)}")

        for symbol, group in panel.groupby("symbol", sort=True):
            group = group.sort_values("date").reset_index(drop=True)
            features = group[self.feature_columns].to_numpy(dtype=np.float32)
            target = pd.to_numeric(group[target_column], errors="coerce").to_numpy(
                dtype=np.float32
            )
            self.groups[str(symbol)] = {
                "features": features,
                "target": target,
                "dates": group["date"].to_numpy(),
            }
            for end_index in range(sequence_length - 1, len(group), stride):
                start_index = end_index - sequence_length + 1
                window = features[start_index : end_index + 1]
                if np.isfinite(target[end_index]):
                    self.samples.append((str(symbol), end_index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        symbol, end_index = self.samples[index]
        group = self.groups[symbol]
        start_index = end_index - self.sequence_length + 1
        values = group["features"][start_index : end_index + 1]
        mask = np.isfinite(values)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "x": torch.from_numpy(values),
            "mask": torch.from_numpy(mask),
            "y": torch.tensor(group["target"][end_index], dtype=torch.float32),
            "symbol": symbol,
            "date": pd.Timestamp(group["dates"][end_index]).isoformat(),
        }
