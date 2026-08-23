"""Physically isolate the final holdout from every research/training code path.

This command is a data-governance operation, not a model evaluation.  It reads
the source panel once, derives the anchored final boundary, writes a research
panel that ends before that boundary, and stores the held-out rows under a
separate sealed directory.  It never computes a target or performance metric.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.datasets import load_feature_manifest
from core.training.lineage import sha256_file
from core.validation.purged_walk_forward import PurgedWalkForwardSplitter
from core.validation.types import load_validation_config


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_parquet_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def seal_final_holdout(
    *,
    source_panel: Path,
    source_manifest: Path,
    validation_config: Path,
    research_panel: Path,
    research_manifest: Path,
    sealed_panel: Path,
    sealed_manifest: Path,
    force: bool = False,
) -> dict[str, Any]:
    outputs = (research_panel, research_manifest, sealed_panel, sealed_manifest)
    existing = [str(path) for path in outputs if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "Refusing to overwrite isolation products without --force: "
            + ", ".join(existing)
        )

    source = pd.read_parquet(source_panel)
    source["date"] = pd.to_datetime(source["date"], errors="raise")
    source = source.sort_values(["date", "symbol"]).reset_index(drop=True)
    manifest = load_feature_manifest(source_manifest)
    source_sha = sha256_file(source_panel)
    if source_sha != manifest.get("panel_sha256"):
        raise ValueError("Source panel checksum does not match source manifest")
    if source.duplicated(["date", "symbol"]).any():
        raise ValueError("Source panel contains duplicate date/symbol rows")

    splitter = PurgedWalkForwardSplitter(load_validation_config(validation_config))
    final_fold = splitter.anchored_final_fold(source["date"].unique())
    boundary = final_fold.validation_dates[0]
    research = source.loc[source["date"] < boundary].copy()
    sealed = source.loc[source["date"] >= boundary].copy()
    if research.empty or sealed.empty:
        raise ValueError("Physical isolation created an empty partition")
    if not research["date"].max() < sealed["date"].min():
        raise AssertionError("Research and sealed partitions overlap")

    # A label at t may use up to purge_horizon future observations.  Redact all
    # targets in the last horizon of the research product so a downstream job
    # cannot accidentally consume a target whose exit lies in sealed data.
    unique_research_dates = tuple(sorted(research["date"].unique()))
    purge_horizon = final_fold.purge_horizon
    redacted_dates = unique_research_dates[-purge_horizon:]
    target_columns = [
        str(column)
        for column in manifest.get("target_columns", [])
        if column in research.columns
    ]
    redaction_mask = research["date"].isin(redacted_dates)
    redacted_cells = int(redaction_mask.sum()) * len(target_columns)
    research.loc[redaction_mask, target_columns] = pd.NA

    _write_parquet_atomic(research_panel, research)
    _write_parquet_atomic(sealed_panel, sealed)
    research_sha = sha256_file(research_panel)
    sealed_sha = sha256_file(sealed_panel)
    generated_at = datetime.now(timezone.utc).isoformat()
    boundary_payload = {
        "fold_id": final_fold.fold_id,
        "validation_start": final_fold.validation_dates[0].isoformat(),
        "validation_end": final_fold.validation_dates[-1].isoformat(),
        "test_start": final_fold.test_dates[0].isoformat(),
        "test_end": final_fold.test_dates[-1].isoformat(),
        "purge_horizon": final_fold.purge_horizon,
        "embargo_days": final_fold.embargo_days,
    }
    research_payload = dict(manifest)
    research_payload.update(
        {
            "schema_version": 2,
            "generated_at_utc": generated_at,
            "rows": int(len(research)),
            "columns": int(len(research.columns)),
            "symbols": sorted(research["symbol"].astype(str).unique().tolist()),
            "symbol_count": int(research["symbol"].nunique()),
            "start": research["date"].min().date().isoformat(),
            "end": research["date"].max().date().isoformat(),
            "panel_path": str(research_panel.resolve()),
            "panel_sha256": research_sha,
            "parent_panel_sha256": source_sha,
            "data_role": "research_only",
            "sealed_final_boundary": boundary_payload,
            "target_redaction": {
                "reason": "prevent labels from crossing into sealed final data",
                "start": pd.Timestamp(redacted_dates[0]).isoformat(),
                "end": pd.Timestamp(redacted_dates[-1]).isoformat(),
                "date_count": len(redacted_dates),
                "target_count": len(target_columns),
                "redacted_cells": redacted_cells,
            },
        }
    )
    sealed_payload = {
        "schema_version": 1,
        "generated_at_utc": generated_at,
        "data_role": "sealed_final_holdout",
        "source_panel_sha256": source_sha,
        "sealed_panel_sha256": sealed_sha,
        "rows": int(len(sealed)),
        "symbols": int(sealed["symbol"].nunique()),
        "start": sealed["date"].min().date().isoformat(),
        "end": sealed["date"].max().date().isoformat(),
        "boundary": boundary_payload,
        "access_policy": "No training, tuning, calibration, router, or research evaluation.",
    }
    _write_json_atomic(research_manifest, research_payload)
    _write_json_atomic(sealed_manifest, sealed_payload)
    return {
        "research_panel": str(research_panel),
        "research_rows": len(research),
        "research_sha256": research_sha,
        "research_end": research["date"].max().date().isoformat(),
        "sealed_rows": len(sealed),
        "sealed_sha256": sealed_sha,
        "sealed_start": sealed["date"].min().date().isoformat(),
        "target_redacted_cells": redacted_cells,
        "performance_metrics_computed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-panel", default="data/processed/model_panel.parquet")
    parser.add_argument("--source-manifest", default="data/processed/feature_manifest.json")
    parser.add_argument("--validation-config", default="config/validation.yaml")
    parser.add_argument("--research-panel", default="data/processed/research_panel.parquet")
    parser.add_argument(
        "--research-manifest", default="data/processed/research_feature_manifest.json"
    )
    parser.add_argument("--sealed-panel", default="data/sealed/time_final.parquet")
    parser.add_argument("--sealed-manifest", default="data/sealed/time_final_manifest.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = seal_final_holdout(
        source_panel=Path(args.source_panel),
        source_manifest=Path(args.source_manifest),
        validation_config=Path(args.validation_config),
        research_panel=Path(args.research_panel),
        research_manifest=Path(args.research_manifest),
        sealed_panel=Path(args.sealed_panel),
        sealed_manifest=Path(args.sealed_manifest),
        force=args.force,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
