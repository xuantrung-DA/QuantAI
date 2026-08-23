"""Phase-3 infrastructure audit. This command does not train any model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from core.experts.registry import ExpertRegistry
from core.experts.specs import ExpertSpec
from core.predictions.oof_store import OOFPredictionStore
from core.router.eligibility import EligibilityFilter
from core.router.learned_config import load_learned_router_config
from core.router.learned_router import LearnedHardRouter
from core.router.learned_selection import CostAwareLearnedSelectionPolicy
from core.router.performance import StaticPerformancePredictor
from core.router.router_context import RouterModelInput
from core.router.types import DataAvailability, PredictionQuery, RoutingRequest
from core.validation.asset_holdout import AssetHoldoutSplitter
from core.validation.purged_walk_forward import PurgedWalkForwardSplitter
from core.validation.types import load_validation_config


def _spec(model_id: str, compute_cost: float, priority: int) -> ExpertSpec:
    return ExpertSpec(
        model_id=model_id, family=model_id, version="phase3_mock_only",
        minimum_history=5, input_lookback=5, required_features=("return_1",),
        supported_horizons=(5,), latency_ms=2.0, compute_cost=compute_cost,
        fallback_priority=priority, enabled=True,
        trained_until=pd.Timestamp("2023-12-31"),
    )


def _mock_oof() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "as_of": ["2024-02-01", "2024-02-01"],
            "symbol": ["PSEUDO_IPO", "PSEUDO_IPO"],
            "horizon": [5, 5], "pseudo_age": [20, 20],
            "model_id": ["xgboost", "lightgbm"],
            "model_version": ["phase3_mock_only", "phase3_mock_only"],
            "trained_until": ["2024-01-01", "2024-01-01"],
            "time_fold_id": ["time_000", "time_000"],
            "asset_fold_id": ["asset_000", "asset_000"],
            "expected_return": [0.01, 0.02], "probability_up": [0.55, 0.60],
            "predicted_std": [0.10, 0.12], "realized_return": [0.015, 0.015],
            "realized_up": [1, 1], "inference_latency_ms": [2.0, 2.0],
            "compute_cost": [1.0, 0.5],
            "feature_version": ["phase3_mock", "phase3_mock"],
            "data_version": ["phase3_mock", "phase3_mock"],
            "training_universe_hash": ["mock_hash", "mock_hash"],
        }
    )
    return OOFPredictionStore.validate(OOFPredictionStore.compute_losses(raw))


def run_audit(panel_path: Path, report_dir: Path) -> dict[str, object]:
    panel = pd.read_parquet(panel_path, columns=["date", "symbol"])
    dates = tuple(pd.to_datetime(panel["date"].unique()))
    symbols = tuple(sorted(panel["symbol"].astype(str).str.upper().unique()))

    validation = load_validation_config()
    time_splitter = PurgedWalkForwardSplitter(validation)
    time_folds = time_splitter.split(dates)
    split_rows: list[dict[str, object]] = []
    leakage_violations = 0
    for fold in time_folds:
        violations = time_splitter.leakage_violations(fold, dates)
        leakage_violations += len(violations)
        split_rows.append(
            {
                "fold_id": fold.fold_id,
                "train_start": fold.train_dates[0], "train_end": fold.train_dates[-1],
                "validation_start": fold.validation_dates[0], "validation_end": fold.validation_dates[-1],
                "test_start": fold.test_dates[0], "test_end": fold.test_dates[-1],
                "violations": "|".join(violations),
            }
        )

    asset_folds = AssetHoldoutSplitter(validation.asset_folds, validation.asset_seed).split(symbols)
    asset_overlap_violations = sum(
        bool(set(fold.train_symbols) & set(fold.holdout_symbols)) for fold in asset_folds
    )
    coverage = [symbol for fold in asset_folds for symbol in fold.holdout_symbols]
    holdout_coverage_ok = sorted(coverage) == sorted(symbols) and len(coverage) == len(set(coverage))

    oof = _mock_oof()
    learned_settings = load_learned_router_config()
    registry = ExpertRegistry()
    # These factories prove that routing itself never loads an expert.
    registry.register(_spec("xgboost", 1.0, 1), lambda: (_ for _ in ()).throw(RuntimeError("expert loaded")))
    registry.register(_spec("lightgbm", 0.5, 0), lambda: (_ for _ in ()).throw(RuntimeError("expert loaded")))
    predictor = StaticPerformancePredictor(
        {"xgboost": (0.10, 0.02, 100), "lightgbm": (0.12, 0.02, 100)}
    )
    router = LearnedHardRouter(
        registry, EligibilityFilter(), predictor,
        CostAwareLearnedSelectionPolicy(learned_settings),
    )
    as_of = pd.Timestamp("2024-02-01")
    query = PredictionQuery("PSEUDO_IPO", as_of, 5)
    request = RoutingRequest(
        query,
        DataAvailability(
            "PSEUDO_IPO", as_of, 20, frozenset({"return_1"}), 1.0,
            pd.Timestamp("2024-01-01"), as_of,
        ),
    )
    context = RouterModelInput(
        "PSEUDO_IPO", as_of, 5,
        ("volatility__mean", "volatility__std", "ood_score"),
        (0.20, 0.05, 0.10), (("sector", "unknown"),), 0.10,
    )
    decision = router.route(request, context)

    passed = (
        leakage_violations == 0 and asset_overlap_violations == 0
        and holdout_coverage_ok and len(oof) == 2
        and len(registry.loaded_model_ids()) == 0
        and not learned_settings.enabled and learned_settings.training_deferred
    )
    summary: dict[str, object] = {
        "status": "PASS" if passed else "FAIL",
        "training_performed": False,
        "training_deferred": learned_settings.training_deferred,
        "learned_router_enabled": learned_settings.enabled,
        "panel_dates": len(dates), "panel_symbols": len(symbols),
        "time_folds": len(time_folds), "time_leakage_violations": leakage_violations,
        "asset_folds": len(asset_folds), "asset_overlap_violations": asset_overlap_violations,
        "holdout_coverage_ok": holdout_coverage_ok,
        "mock_oof_rows_validated": len(oof),
        "mock_router_selected": decision.selected_expert,
        "experts_loaded_during_routing": list(registry.loaded_model_ids()),
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(split_rows).to_csv(report_dir / "phase3_split_audit.csv", index=False)
    (report_dir / "phase3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("data/processed/model_panel.parquet"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/router"))
    args = parser.parse_args()
    summary = run_audit(args.panel, args.report_dir)
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
