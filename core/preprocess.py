"""Build the normalized, leakage-aware QuantAI model panel.

Run from the project root:

    python -m core.preprocess --config config/pipeline.yaml --with-eda
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.config import load_config, resolve_path
from core.features import (
    IDENTIFIER_COLUMNS,
    RAW_MARKET_COLUMNS,
    add_asset_features,
    add_cross_asset_features,
    add_macro_derived_features,
    add_prediction_labels,
    sanitize_numeric_features,
)


REQUIRED_MARKET_COLUMNS = {"date", *RAW_MARKET_COLUMNS}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
    temporary.replace(path)


def load_market_panel(directory: str | Path) -> pd.DataFrame:
    market_directory = resolve_path(directory)
    files = sorted(market_directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No market CSV files found in {market_directory}")

    frames: list[pd.DataFrame] = []
    for path in files:
        frame = pd.read_csv(path, parse_dates=["date"])
        missing_columns = REQUIRED_MARKET_COLUMNS.difference(frame.columns)
        if missing_columns:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing_columns)}")
        frame = frame[["date", *RAW_MARKET_COLUMNS]].copy()
        for column in RAW_MARKET_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.insert(1, "symbol", path.stem.upper())
        frame = frame.drop_duplicates("date", keep="last").sort_values("date")
        if frame["date"].isna().any():
            raise ValueError(f"Invalid dates found in {path}")
        if frame["close"].isna().any() or frame["adj_close"].isna().any():
            raise ValueError(f"Missing close prices found in {path}")
        if (frame[["open", "high", "low", "close", "adj_close"]] <= 0.0).any().any():
            raise ValueError(f"Non-positive prices found in {path}")
        frames.append(frame)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    if panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate date/symbol observations found in market panel")
    return panel


def _load_macro_series(path: Path, lag_business_days: int) -> pd.DataFrame:
    frame = pd.read_csv(path, na_values=["."], parse_dates=["date"])
    if not {"date", "value"}.issubset(frame.columns):
        raise ValueError(f"Unexpected macro schema in {path}")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "value"]).drop_duplicates("date", keep="last")
    frame = frame.sort_values("date").rename(columns={"date": "source_date"})
    frame["available_date"] = frame["source_date"] + pd.offsets.BDay(lag_business_days)
    return frame[["available_date", "source_date", "value"]]


def asof_join_macro(
    panel: pd.DataFrame,
    directory: str | Path,
    publication_lags: dict[str, int],
) -> pd.DataFrame:
    macro_directory = resolve_path(directory)
    result = panel.sort_values("date").copy()
    for series_id, lag in publication_lags.items():
        path = macro_directory / f"{series_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Configured macro series is missing: {path}")
        macro = _load_macro_series(path, int(lag))
        prefix = f"macro_{series_id.lower()}"
        macro = macro.rename(
            columns={"source_date": f"{prefix}_source_date", "value": prefix}
        )
        result = pd.merge_asof(
            result.sort_values("date"),
            macro.sort_values("available_date"),
            left_on="date",
            right_on="available_date",
            direction="backward",
            allow_exact_matches=True,
        )
        result[f"{prefix}_age_days"] = (
            result["date"] - result[f"{prefix}_source_date"]
        ).dt.days.astype("float32")
        result = result.drop(columns=["available_date", f"{prefix}_source_date"])
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)


def _column_schema(frame: pd.DataFrame) -> dict[str, list[str]]:
    targets = sorted(column for column in frame.columns if column.startswith("target_"))
    raw_and_identifiers = set(IDENTIFIER_COLUMNS + RAW_MARKET_COLUMNS + ["history_index"])
    features = [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in raw_and_identifiers and column not in targets
    ]
    return {
        "identifier_columns": IDENTIFIER_COLUMNS,
        "raw_market_columns": RAW_MARKET_COLUMNS,
        "numeric_feature_columns": sorted(features),
        "categorical_feature_columns": ["symbol"],
        "target_columns": targets,
    }


def _optimize_numeric_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    conversions: dict[str, str] = {
        column: "float32"
        for column in frame.select_dtypes(include=["float64"]).columns
    }
    for column in frame.select_dtypes(include=["int64"]).columns:
        if column != "volume":
            conversions[column] = "int32"
    return frame.astype(conversions) if conversions else frame.copy()


def build_model_panel(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    paths = config["resolved_paths"]
    print("[1/6] Loading and validating raw market data", flush=True)
    market = load_market_panel(paths["raw_market"])

    print("[2/6] Computing causal per-asset features", flush=True)
    panel = add_asset_features(market, config)

    print("[3/6] Computing cross-asset and cross-sectional features", flush=True)
    panel = add_cross_asset_features(panel, config)

    print("[4/6] Joining macro data by information-availability date", flush=True)
    panel = asof_join_macro(
        panel,
        paths["raw_macro"],
        config["macro"]["publication_lags_business_days"],
    )
    panel = add_macro_derived_features(panel)

    print("[5/6] Building executable next-open labels", flush=True)
    panel = add_prediction_labels(panel, config)
    # Defragment after adding many feature columns; this also improves Parquet
    # serialization and subsequent model slicing performance.
    panel = sanitize_numeric_features(panel).copy()
    panel["history_index"] = panel.groupby("symbol").cumcount().astype("int32")

    start_date = config["data"].get("start_date")
    end_date = config["data"].get("end_date")
    if start_date:
        panel = panel.loc[panel["date"] >= pd.Timestamp(start_date)]
    if end_date:
        panel = panel.loc[panel["date"] <= pd.Timestamp(end_date)]
    panel = panel.loc[panel["history_index"] >= int(config["data"]["min_history"]) - 1]
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    panel = _optimize_numeric_dtypes(panel)

    schema = _column_schema(panel)
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": config["config_path"],
        "rows": int(len(panel)),
        "columns": int(len(panel.columns)),
        "symbols": sorted(panel["symbol"].unique().tolist()),
        "symbol_count": int(panel["symbol"].nunique()),
        "start": panel["date"].min().date().isoformat(),
        "end": panel["date"].max().date().isoformat(),
        "label_timing": {
            "decision": "after close t",
            "execution": "adjusted open t+1",
            "exit": "adjusted close t+h",
            "cost_buffer_bps": float(config["labels"]["cost_buffer_bps"]),
        },
        "macro_publication_lags_business_days": config["macro"][
            "publication_lags_business_days"
        ],
        "column_dtypes": {column: str(dtype) for column, dtype in panel.dtypes.items()},
        **schema,
    }
    return panel, metadata


def save_outputs(
    panel: pd.DataFrame, metadata: dict[str, Any], output_directory: str | Path
) -> tuple[Path, Path]:
    output = resolve_path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    panel_path = output / "model_panel.parquet"
    metadata_path = output / "feature_manifest.json"

    print("[6/6] Writing compressed panel and feature manifest", flush=True)
    _atomic_parquet(panel, panel_path)
    metadata = dict(metadata)
    metadata["panel_path"] = str(panel_path)
    metadata["panel_sha256"] = _sha256(panel_path)
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)
    return panel_path, metadata_path


def run(config_path: str | Path | None = None) -> tuple[Path, Path]:
    config = load_config(config_path)
    panel, metadata = build_model_panel(config)
    return save_outputs(panel, metadata, config["resolved_paths"]["processed"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pipeline.yaml")
    parser.add_argument(
        "--with-eda", action="store_true", help="Generate EDA artifacts after preprocessing"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    panel_path, manifest_path = run(args.config)
    print(f"Panel: {panel_path}")
    print(f"Manifest: {manifest_path}")
    if args.with_eda:
        from core.eda import run as run_eda

        report_path = run_eda(args.config, panel_path)
        print(f"EDA report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
