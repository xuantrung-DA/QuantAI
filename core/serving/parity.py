"""Parity audit between research bundles and exported native serving artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.serving.native_tree import NativeTreeRuntime
from core.training.artifacts import load_tree_bundle


def audit_native_parity(
    regression_bundle_path: str | Path,
    binary_bundle_path: str | Path,
    registry_path: str | Path,
    panel: pd.DataFrame,
    rows: pd.DataFrame,
    *,
    tolerance: float = 1e-8,
) -> dict[str, object]:
    regression = load_tree_bundle(regression_bundle_path)
    binary = load_tree_bundle(binary_bundle_path)
    runtime = NativeTreeRuntime.from_registry(registry_path, allow_candidate=True)
    features = list(regression["features"])
    values = rows[["as_of", "symbol"]].drop_duplicates().merge(
        panel.rename(columns={"date": "as_of"})[["as_of", "symbol", *features]],
        on=["as_of", "symbol"],
        how="inner",
        validate="one_to_one",
    )
    if len(values) != len(rows[["as_of", "symbol"]].drop_duplicates()):
        raise ValueError("Parity panel coverage is incomplete")
    frame = values[features].astype("float32")
    legacy_return = np.asarray(regression["model"].predict(frame), dtype=float)
    scaler = regression.get("target_scaler")
    if scaler is not None:
        legacy_return = scaler.inverse_transform(legacy_return)
    legacy_probability = np.asarray(binary["model"].predict_proba(frame), dtype=float)[:, 1]
    calibrator = binary.get("calibrator")
    if calibrator is not None:
        legacy_probability = calibrator.predict(legacy_probability)
    uncertainty = regression["uncertainty"]
    legacy_std = uncertainty.predict(frame[uncertainty.feature_name].to_numpy())
    native = [runtime.predict(row) for row in values[features].to_dict(orient="records")]
    native_return = np.asarray([item.expected_return for item in native])
    native_probability = np.asarray([item.probability_up for item in native])
    native_std = np.asarray([item.predicted_std for item in native])
    differences = {
        "expected_return_max_abs": float(np.max(np.abs(legacy_return - native_return))),
        "probability_up_max_abs": float(np.max(np.abs(legacy_probability - native_probability))),
        "predicted_std_max_abs": float(np.max(np.abs(legacy_std - native_std))),
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(values),
        "tolerance": tolerance,
        "max_absolute_differences": differences,
        "parity_pass": bool(max(differences.values()) <= tolerance),
        "registry_status": runtime.registry["status"],
        "promotion_performed": False,
        "sealed_final_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression-bundle", required=True)
    parser.add_argument("--binary-bundle", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--oof", required=True)
    parser.add_argument("--time-fold", required=True)
    parser.add_argument("--asset-fold", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--horizon", required=True, type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    regression = load_tree_bundle(args.regression_bundle)
    panel = pd.read_parquet(args.panel, columns=["date", "symbol", *regression["features"]])
    oof = pd.read_parquet(args.oof)
    rows = oof.loc[
        oof["time_fold_id"].eq(args.time_fold)
        & oof["asset_fold_id"].eq(args.asset_fold)
        & oof["model_id"].eq(args.model)
        & oof["horizon"].eq(args.horizon)
    ]
    report = audit_native_parity(
        args.regression_bundle,
        args.binary_bundle,
        args.registry,
        panel,
        rows,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "rows": report["rows"], "parity_pass": report["parity_pass"]}, indent=2))


if __name__ == "__main__":
    main()
