"""Convert research joblib bundles into checksum-addressed native serving files."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from core.training.artifacts import load_tree_bundle
from core.training.lineage import sha256_file


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _calibration_payload(calibrator: Any) -> dict[str, Any]:
    if calibrator is None or calibrator.model is None:
        return {"method": "none"}
    return {
        "method": "platt",
        "coef": float(calibrator.model.coef_[0, 0]),
        "intercept": float(calibrator.model.intercept_[0]),
    }


def export_tree_pair(
    regression_bundle_path: str | Path,
    binary_bundle_path: str | Path,
    *,
    output_root: str | Path,
    plan_sha256: str,
    supported_symbols: list[str],
) -> dict[str, Any]:
    regression_path = Path(regression_bundle_path)
    binary_path = Path(binary_bundle_path)
    regression_manifest = json.loads((regression_path.parent / "manifest.json").read_text(encoding="utf-8"))
    binary_manifest = json.loads((binary_path.parent / "manifest.json").read_text(encoding="utf-8"))
    if not regression_manifest.get("serving_eligible") or not binary_manifest.get("serving_eligible"):
        raise ValueError("Source fold artifacts are not serving-eligible")
    regression = load_tree_bundle(regression_path)
    binary = load_tree_bundle(binary_path)
    if regression["objective"] != "regression" or binary["objective"] != "binary":
        raise ValueError("Exporter requires regression and binary bundles")
    for key in ("model_name", "horizon", "features", "trained_until"):
        if regression[key] != binary[key]:
            raise ValueError(f"Bundle mismatch: {key}")
    uncertainty = regression.get("uncertainty")
    if uncertainty is None:
        raise ValueError("Regression artifact has no uncertainty model")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    model_name = str(regression["model_name"])
    if model_name == "lightgbm":
        regression_model = output / "regression.txt"
        binary_model = output / "binary.txt"
        regression["model"].booster_.save_model(str(regression_model))
        binary["model"].booster_.save_model(str(binary_model))
        model_format = "lightgbm_text"
    elif model_name == "xgboost":
        regression_model = output / "regression.json"
        binary_model = output / "binary.json"
        regression["model"].save_model(str(regression_model))
        binary["model"].save_model(str(binary_model))
        model_format = "xgboost_json"
    else:
        raise ValueError(f"Unsupported tree model: {model_name}")
    target_scaler = regression.get("target_scaler")
    metadata = {
        "schema_version": 1,
        "model_name": model_name,
        "horizon": int(regression["horizon"]),
        "features": list(regression["features"]),
        "trained_until": str(regression["trained_until"]),
        "target_scaler": target_scaler.to_dict() if target_scaler is not None else None,
        "calibration": _calibration_payload(binary.get("calibrator")),
        "uncertainty": asdict(uncertainty),
        "supported_symbols": sorted(set(supported_symbols)),
        "source": {
            "plan_sha256": plan_sha256,
            "regression_bundle_sha256": sha256_file(regression_path),
            "binary_bundle_sha256": sha256_file(binary_path),
            "time_fold_id": regression_manifest["time_fold_id"],
            "asset_fold_id": regression_manifest["asset_fold_id"],
        },
        "promotion_blocker": "research fold artifact; alpha gate failed",
    }
    metadata_path = output / "metadata.json"
    _atomic_json(metadata_path, metadata)
    artifacts = [
        {"role": "regression_model", "path": str(regression_model), "format": model_format, "sha256": sha256_file(regression_model)},
        {"role": "binary_model", "path": str(binary_model), "format": model_format, "sha256": sha256_file(binary_model)},
        {"role": "metadata", "path": str(metadata_path), "format": "json", "sha256": sha256_file(metadata_path)},
    ]
    registry = {
        "schema_version": 1,
        "status": "candidate",
        "version": f"{model_name}-h{regression['horizon']}-{regression_manifest['time_fold_id']}-{regression_manifest['asset_fold_id']}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
        "broker_execution_enabled": False,
        "final_holdout_evaluated": False,
        "promotion_blockers": ["router predictive gate failed", "portfolio excess-alpha gate failed"],
    }
    _atomic_json(output / "candidate_registry.json", registry)
    return registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression-bundle", required=True)
    parser.add_argument("--binary-bundle", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--supported-symbols", nargs="+", required=True)
    args = parser.parse_args()
    registry = export_tree_pair(
        args.regression_bundle,
        args.binary_bundle,
        output_root=args.output_root,
        plan_sha256=args.plan_sha256,
        supported_symbols=args.supported_symbols,
    )
    print(json.dumps({"registry": str(Path(args.output_root) / "candidate_registry.json"), "status": registry["status"]}, indent=2))


if __name__ == "__main__":
    main()
