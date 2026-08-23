"""Leakage-safe XGBoost/LightGBM fold trainers behind the execution gate."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from core.training.contracts import FoldData, TrainingOutput, TrainingRequest
from core.training.metrics import (
    ProbabilityCalibrator,
    ResidualUncertainty,
    RobustTargetScaler,
    binary_metrics,
    regression_metrics,
)
from core.training.types import TrainingSettings


class TreeExpertTrainer:
    def __init__(self, settings: TrainingSettings) -> None:
        self.settings = settings

    @staticmethod
    def _matrix(frame: pd.DataFrame, request: TrainingRequest) -> pd.DataFrame:
        return frame.loc[:, request.feature_columns].astype("float32")

    def _build_model(
        self,
        request: TrainingRequest,
        *,
        n_estimators: int | None = None,
        early_stopping: bool = True,
    ) -> Any:
        parameters = dict(request.parameters)
        stopping_rounds = int(parameters.pop("early_stopping_rounds", 50))
        if n_estimators is not None:
            parameters["n_estimators"] = int(n_estimators)
        parameters["random_state"] = request.seed
        parameters.setdefault("n_jobs", self.settings.tree_threads)
        if request.model_name == "xgboost":
            from xgboost import XGBClassifier, XGBRegressor

            if early_stopping:
                parameters["early_stopping_rounds"] = stopping_rounds
            parameters.setdefault("tree_method", "hist")
            if request.objective == "regression":
                return XGBRegressor(
                    objective="reg:squarederror", eval_metric="mae", **parameters
                )
            return XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", **parameters
            )
        if request.model_name == "lightgbm":
            from lightgbm import LGBMClassifier, LGBMRegressor

            parameters["verbosity"] = -1
            model = (
                LGBMRegressor(objective="regression_l1", **parameters)
                if request.objective == "regression"
                else LGBMClassifier(objective="binary", **parameters)
            )
            setattr(
                model,
                "_quantai_early_stopping_rounds",
                stopping_rounds if early_stopping else None,
            )
            return model
        raise KeyError(f"Unsupported tree model: {request.model_name}")

    def _fit_model(
        self,
        model: Any,
        request: TrainingRequest,
        x_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        x_validation: pd.DataFrame | None = None,
        y_validation: np.ndarray | pd.Series | None = None,
    ) -> None:
        if x_validation is None or y_validation is None:
            model.fit(x_train, y_train)
            return
        if request.model_name == "xgboost":
            model.fit(
                x_train,
                y_train,
                eval_set=[(x_validation, y_validation)],
                verbose=False,
            )
            return
        import lightgbm as lgb

        rounds = getattr(model, "_quantai_early_stopping_rounds")
        callbacks = [lgb.early_stopping(int(rounds), verbose=False)] if rounds else []
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_validation, y_validation)],
            callbacks=callbacks,
        )

    @staticmethod
    def _selected_tree_count(model: Any) -> int:
        value = getattr(model, "best_iteration", None)
        if value is None:
            value = getattr(model, "best_iteration_", None)
        if value is None:
            return max(int(getattr(model, "n_estimators", 1)), 1)
        if model.__class__.__module__.startswith("xgboost"):
            return int(value) + 1
        return max(int(value), 1)

    def _calibration_partitions(
        self, frame: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        dates = tuple(sorted(frame["date"].unique()))
        split = int(len(dates) * self.settings.calibration_selection_fraction)
        gap = 20
        fit_dates = dates[: max(0, split - gap)]
        selection_dates = dates[split:]
        return (
            frame.loc[frame["date"].isin(fit_dates)],
            frame.loc[frame["date"].isin(selection_dates)],
        )

    def fit(self, request: TrainingRequest, data: FoldData) -> TrainingOutput:
        if request.family != "tree" or request.objective not in {"regression", "binary"}:
            raise ValueError("TreeExpertTrainer received an incompatible request")
        target = request.target_columns[0]
        x_inner_train = self._matrix(data.early_stopping_train, request)
        x_early = self._matrix(data.early_stopping, request)
        x_train = self._matrix(data.train, request)
        x_validation = self._matrix(data.validation, request)
        x_test = self._matrix(data.test, request)
        y_inner_train = data.early_stopping_train[target].astype("float32")
        y_early = data.early_stopping[target].astype("float32")
        y_train = data.train[target].astype("float32")
        y_validation = data.validation[target].astype("float32")
        y_test = data.test[target].astype("float32")

        target_scaler = None
        if request.objective == "regression":
            selection_scaler = RobustTargetScaler.fit(
                y_inner_train.to_numpy(),
                floor=self.settings.regression_target_scale_floor,
            )
            selection_y_train = selection_scaler.transform(y_inner_train.to_numpy())
            selection_y_early = selection_scaler.transform(y_early.to_numpy())
        else:
            selection_y_train = y_inner_train
            selection_y_early = y_early

        selection_model = self._build_model(request, early_stopping=True)
        self._fit_model(
            selection_model,
            request,
            x_inner_train,
            selection_y_train,
            x_early,
            selection_y_early,
        )
        selected_trees = self._selected_tree_count(selection_model)

        # Refit on full outer train with the iteration count chosen exclusively
        # by the nested early-stopping split. Outer validation remains unseen.
        model = self._build_model(
            request, n_estimators=selected_trees, early_stopping=False
        )
        if request.objective == "regression":
            target_scaler = RobustTargetScaler.fit(
                y_train.to_numpy(),
                floor=self.settings.regression_target_scale_floor,
            )
            final_y_train = target_scaler.transform(y_train.to_numpy())
        else:
            final_y_train = y_train
        self._fit_model(model, request, x_train, final_y_train)

        start = perf_counter()
        calibrator = None
        uncertainty = None
        diagnostics: dict[str, Any] = {
            "protocol": "nested_early_stop_then_outer_train_refit",
            "inner_train_rows": len(data.early_stopping_train),
            "early_stopping_rows": len(data.early_stopping),
            "outer_train_rows": len(data.train),
            "calibration_rows": len(data.validation),
            "selected_trees": selected_trees,
            "test_used_for_selection": False,
        }
        if request.objective == "regression":
            validation_prediction = target_scaler.inverse_transform(model.predict(x_validation))
            test_prediction = target_scaler.inverse_transform(model.predict(x_test))
            volatility_column = request.uncertainty_feature
            uncertainty = ResidualUncertainty.from_validation(
                y_validation.to_numpy(),
                validation_prediction,
                data.validation[volatility_column].to_numpy(),
                floor=self.settings.uncertainty_floor,
                feature_name=volatility_column,
            )
            predicted_std = uncertainty.predict(data.test[volatility_column].to_numpy())
            metrics = regression_metrics(
                y_test.to_numpy(), test_prediction, data.test["date"]
            )
            baseline = regression_metrics(
                y_test.to_numpy(), np.zeros(len(y_test)), data.test["date"]
            )
            diagnostics["prediction"] = {
                "std": float(np.std(test_prediction)),
                "unique_rounded_12dp": int(len(np.unique(np.round(test_prediction, 12)))),
                "constant": bool(np.std(test_prediction) < 1e-10),
                "target_scaler": target_scaler.to_dict(),
            }
            predictions = pd.DataFrame(
                {
                    "as_of": data.test["date"].to_numpy(),
                    "symbol": data.test["symbol"].to_numpy(),
                    "expected_return": test_prediction,
                    "predicted_std": predicted_std,
                    "realized_return": y_test.to_numpy(),
                }
            )
        else:
            validation_raw = np.asarray(model.predict_proba(x_validation)[:, 1], dtype=float)
            test_raw = np.asarray(model.predict_proba(x_test)[:, 1], dtype=float)
            fit_frame, selection_frame = self._calibration_partitions(data.validation)
            calibration_method = "none"
            selection_metrics: dict[str, Any] = {"eligible": False}
            if (
                self.settings.probability_calibration == "platt"
                and len(fit_frame) >= self.settings.calibration_min_rows
                and len(selection_frame) >= self.settings.calibration_min_rows
            ):
                # reset_index in materialization guarantees positional indices.
                fit_indices = fit_frame.index.to_numpy()
                selection_indices = selection_frame.index.to_numpy()
                candidate = ProbabilityCalibrator("platt").fit(
                    validation_raw[fit_indices], y_validation.iloc[fit_indices].to_numpy()
                )
                raw_selection = binary_metrics(
                    y_validation.iloc[selection_indices].to_numpy(),
                    validation_raw[selection_indices],
                )
                platt_selection = binary_metrics(
                    y_validation.iloc[selection_indices].to_numpy(),
                    candidate.predict(validation_raw[selection_indices]),
                )
                improved = (
                    platt_selection["log_loss"]
                    + self.settings.calibration_improvement_tolerance
                    < raw_selection["log_loss"]
                )
                calibration_method = "platt" if improved else "none"
                selection_metrics = {
                    "eligible": True,
                    "fit_rows": len(fit_frame),
                    "selection_rows": len(selection_frame),
                    "raw": raw_selection,
                    "platt": platt_selection,
                    "selected": calibration_method,
                }
            calibrator = ProbabilityCalibrator(calibration_method).fit(
                validation_raw, y_validation.to_numpy()
            )
            probability = calibrator.predict(test_raw)
            metrics = binary_metrics(y_test.to_numpy(), probability)
            raw_test_metrics = binary_metrics(y_test.to_numpy(), test_raw)
            prior = float(y_train.mean())
            baseline = binary_metrics(y_test.to_numpy(), np.full(len(y_test), prior))
            diagnostics["calibration"] = {
                "selection": selection_metrics,
                "selected_method": calibration_method,
                "raw_test_metrics_report_only": raw_test_metrics,
            }
            diagnostics["prediction"] = {
                "std": float(np.std(probability)),
                "unique_rounded_12dp": int(len(np.unique(np.round(probability, 12)))),
                "constant": bool(np.std(probability) < 1e-10),
            }
            predictions = pd.DataFrame(
                {
                    "as_of": data.test["date"].to_numpy(),
                    "symbol": data.test["symbol"].to_numpy(),
                    "raw_probability_up": test_raw,
                    "probability_up": probability,
                    "realized_up": y_test.astype(int).to_numpy(),
                }
            )
        elapsed_ms = (perf_counter() - start) * 1000.0
        predictions["inference_latency_ms"] = elapsed_ms / max(len(predictions), 1)
        predictions["compute_cost"] = request.relative_compute_units
        predictions["run_id"] = request.run_id
        predictions["model_id"] = request.model_name
        predictions["horizon"] = request.horizon
        predictions["time_fold_id"] = request.time_fold_id
        predictions["asset_fold_id"] = request.asset_fold_id
        constant_prediction = bool(diagnostics["prediction"]["constant"])
        diagnostics["serving_eligible"] = not constant_prediction
        diagnostics["ineligibility_reasons"] = (
            ["constant_prediction"] if constant_prediction else []
        )
        return TrainingOutput(
            run_id=request.run_id,
            model=model,
            calibrator=calibrator,
            uncertainty=uncertainty,
            metrics=metrics,
            baseline_metrics=baseline,
            predictions=predictions,
            best_iteration=selected_trees,
            model_format="joblib",
            target_scaler=target_scaler,
            diagnostics=diagnostics,
        )
