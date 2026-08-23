from __future__ import annotations

import json

import pandas as pd

from core.predictions.oof_store import OOFPredictionStore
from core.router.training import RouterTrainingSettings, train_walk_forward_router


def _router_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    panel = []
    dates = pd.date_range("2020-01-01", periods=15, freq="B")
    symbols = ("AAA", "BBB", "CCC", "DDD")
    for date_index, date in enumerate(dates):
        fold = f"time_{date_index // 3:03d}"
        for symbol_index, symbol in enumerate(symbols):
            asset_fold = f"asset_{symbol_index // 2:03d}"
            regime = 1.0 if (date_index + symbol_index) % 2 else -1.0
            realized = 0.02 if regime > 0 else -0.02
            panel.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "volatility_20": regime,
                }
            )
            for model in ("lightgbm", "xgboost"):
                xgboost_wins = regime > 0
                model_wins = xgboost_wins if model == "xgboost" else not xgboost_wins
                prediction = realized if model_wins else -realized
                probability = 0.9 if prediction > 0 else 0.1
                rows.append(
                    {
                        "as_of": date,
                        "symbol": symbol,
                        "horizon": 5,
                        "pseudo_age": pd.NA,
                        "model_id": model,
                        "model_version": f"{model}-test",
                        "trained_until": date - pd.Timedelta(days=10),
                        "time_fold_id": fold,
                        "asset_fold_id": asset_fold,
                        "expected_return": prediction,
                        "probability_up": probability,
                        "predicted_std": 0.02,
                        "realized_return": realized,
                        "realized_up": int(realized > 0),
                        "inference_latency_ms": 1.0,
                        "compute_cost": 1.0 if model == "lightgbm" else 1.3,
                        "feature_version": "test",
                        "data_version": "test",
                        "training_universe_hash": "a" * 64,
                    }
                )
    return OOFPredictionStore.compute_losses(pd.DataFrame(rows)), pd.DataFrame(panel)


def test_router_training_is_time_and_asset_held_out_and_exports_json(tmp_path) -> None:
    oof, panel = _router_fixture()
    settings = RouterTrainingSettings(
        models=("lightgbm", "xgboost"),
        horizons=(5,),
        minimum_prior_time_folds=2,
        random_seed=7,
        logistic_c=1.0,
        maximum_iterations=200,
        regression_loss_weight=0.5,
        binary_loss_weight=0.5,
        compute_penalty=0.0,
        hysteresis_probability_margin=0.0,
        features=("volatility_20",),
        acceptance={
            "minimum_evaluation_time_folds": 2.0,
            "minimum_relative_loss_improvement_vs_static": 0.01,
            "minimum_fold_cells_improved_percent": 50.0,
            "maximum_switch_rate": 1.0,
        },
    )
    report, routed, decisions = train_walk_forward_router(
        oof,
        panel,
        settings=settings,
        plan_sha256="b" * 64,
        artifact_root=tmp_path / "models",
    )
    assert report["sealed_final_accessed"] is False
    assert report["cell_count"] == 6
    assert report["router_predictive_gate_pass"] is True
    assert len(routed) == 36
    assert len(decisions) == 36
    assert set(decisions["selected_expert"]) == {"lightgbm", "xgboost"}
    assert routed["model_id"].eq("learned_router").all()
    for cell in report["cells"]:
        artifact = json.loads((tmp_path / "models" / f"h5/{cell['evaluation_time_fold']}/{cell['held_out_asset_fold']}.json").read_text())
        assert cell["held_out_asset_fold"] not in artifact["training_asset_folds"]
        assert pd.Timestamp(artifact["trained_until"]) < pd.Timestamp(cell["test_start"])
