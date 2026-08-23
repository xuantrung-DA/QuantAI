"""Validated, appendable out-of-fold expert prediction store."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd


class OOFSchemaError(ValueError):
    pass


class OOFPredictionStore:
    """Parquet store that preserves enough lineage to train a router safely."""

    REQUIRED_COLUMNS = (
        "as_of",
        "symbol",
        "horizon",
        "pseudo_age",
        "model_id",
        "model_version",
        "trained_until",
        "time_fold_id",
        "asset_fold_id",
        "expected_return",
        "probability_up",
        "predicted_std",
        "realized_return",
        "realized_up",
        "regression_loss",
        "brier_loss",
        "inference_latency_ms",
        "compute_cost",
        "feature_version",
        "data_version",
        "training_universe_hash",
    )
    KEY_COLUMNS = (
        "as_of",
        "symbol",
        "horizon",
        "pseudo_age",
        "model_id",
        "model_version",
        "time_fold_id",
        "asset_fold_id",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.manifest_path = self.path.with_suffix(".manifest.json")

    @classmethod
    def compute_losses(cls, frame: pd.DataFrame, huber_delta: float = 0.01) -> pd.DataFrame:
        if huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        result = frame.copy()
        required = {"expected_return", "probability_up", "realized_return", "realized_up"}
        missing = required - set(result.columns)
        if missing:
            raise OOFSchemaError(f"Cannot compute losses; missing columns: {sorted(missing)}")
        residual = result["expected_return"].astype(float) - result["realized_return"].astype(float)
        absolute = residual.abs()
        result["regression_loss"] = np.where(
            absolute <= huber_delta,
            0.5 * residual.pow(2),
            huber_delta * (absolute - 0.5 * huber_delta),
        )
        result["brier_loss"] = (
            result["probability_up"].astype(float) - result["realized_up"].astype(float)
        ).pow(2)
        return result

    @classmethod
    def validate(cls, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(cls.REQUIRED_COLUMNS) - set(frame.columns)
        if missing:
            raise OOFSchemaError(f"Missing OOF columns: {sorted(missing)}")
        result = frame.loc[:, cls.REQUIRED_COLUMNS].copy()
        result["as_of"] = pd.to_datetime(result["as_of"], errors="raise")
        result["trained_until"] = pd.to_datetime(result["trained_until"], errors="raise")
        if result[list(cls.KEY_COLUMNS)].isna().any().any():
            # pseudo_age is allowed to be NA for non-pseudo-IPO samples.
            nulls = result[list(cls.KEY_COLUMNS)].isna()
            illegal = nulls.drop(columns=["pseudo_age"]).any().any()
            if illegal:
                raise OOFSchemaError("OOF key contains null values")
        normalized_key = result[list(cls.KEY_COLUMNS)].copy()
        normalized_key["pseudo_age"] = normalized_key["pseudo_age"].fillna(-1)
        if normalized_key.duplicated().any():
            raise OOFSchemaError("Duplicate OOF prediction key")
        if (result["trained_until"] >= result["as_of"]).any():
            raise OOFSchemaError("trained_until must be strictly earlier than prediction as_of")
        if (pd.to_numeric(result["horizon"], errors="coerce") < 1).any():
            raise OOFSchemaError("horizon must be positive")
        probability = pd.to_numeric(result["probability_up"], errors="coerce")
        if probability.isna().any() or ((probability < 0) | (probability > 1)).any():
            raise OOFSchemaError("probability_up must be finite and in [0, 1]")
        numeric = (
            "expected_return",
            "predicted_std",
            "realized_return",
            "realized_up",
            "regression_loss",
            "brier_loss",
            "inference_latency_ms",
            "compute_cost",
        )
        values = result.loc[:, numeric].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise OOFSchemaError("OOF numeric values must be finite")
        if (values[["predicted_std", "regression_loss", "brier_loss", "inference_latency_ms", "compute_cost"]] < 0).any().any():
            raise OOFSchemaError("Uncertainty, loss, latency, and cost must be non-negative")
        if not result["realized_up"].isin((0, 1, False, True)).all():
            raise OOFSchemaError("realized_up must be binary")
        for column in ("symbol", "model_id", "model_version", "time_fold_id", "asset_fold_id", "feature_version", "data_version", "training_universe_hash"):
            result[column] = result[column].astype(str)
            if result[column].str.strip().eq("").any():
                raise OOFSchemaError(f"{column} must not be empty")
        return result.sort_values(list(cls.KEY_COLUMNS), na_position="first").reset_index(drop=True)

    @staticmethod
    def training_universe_hash(symbols: list[str] | tuple[str, ...]) -> str:
        normalized = "\n".join(sorted({str(symbol).upper() for symbol in symbols}))
        return hashlib.sha256(normalized.encode()).hexdigest()

    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=self.REQUIRED_COLUMNS)
        return self.validate(pd.read_parquet(self.path))

    def write(self, frame: pd.DataFrame, append: bool = False) -> dict[str, Any]:
        combined = frame
        if append and self.path.exists():
            combined = pd.concat([self.read(), frame], ignore_index=True)
        validated = self.validate(combined)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.stem}-", suffix=".parquet", dir=self.path.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            validated.to_parquet(temporary, index=False, compression="zstd")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        checksum = hashlib.sha256(self.path.read_bytes()).hexdigest()
        manifest = {
            "schema_version": 1,
            "rows": len(validated),
            "sha256": checksum,
            "minimum_as_of": validated["as_of"].min().isoformat(),
            "maximum_as_of": validated["as_of"].max().isoformat(),
            "models": sorted(validated["model_id"].unique().tolist()),
            "time_folds": sorted(validated["time_fold_id"].unique().tolist()),
            "asset_folds": sorted(validated["asset_fold_id"].unique().tolist()),
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
