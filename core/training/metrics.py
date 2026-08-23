"""Prediction metrics, validation-only calibration and residual uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


def huber_loss(y_true: np.ndarray, y_pred: np.ndarray, delta: float = 0.01) -> float:
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    absolute = np.abs(residual)
    values = np.where(
        absolute <= delta,
        0.5 * residual**2,
        delta * (absolute - 0.5 * delta),
    )
    return float(np.mean(values))


def expected_calibration_error(
    y_true: np.ndarray,
    probability: np.ndarray,
    bins: int = 10,
) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(np.digitize(p, edges[1:-1], right=True), bins - 1)
    total = len(y)
    if total == 0:
        raise ValueError("Cannot calculate calibration on an empty sample")
    error = 0.0
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            error += float(mask.mean()) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return error


def _rank_ic_by_date(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: pd.Series | np.ndarray,
) -> float:
    frame = pd.DataFrame({"date": pd.to_datetime(dates), "y": y_true, "p": y_pred})
    values = []
    for _, group in frame.groupby("date", sort=False):
        if len(group) >= 3 and group["y"].nunique() > 1 and group["p"].nunique() > 1:
            values.append(float(group["y"].corr(group["p"], method="spearman")))
    return float(np.nanmean(values)) if values else 0.0


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: pd.Series | np.ndarray,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y, prediction)),
        "huber": huber_loss(y, prediction),
        "r2": float(r2_score(y, prediction)) if len(y) >= 2 else 0.0,
        "rank_ic": _rank_ic_by_date(y, prediction, dates),
        "directional_accuracy": float(np.mean((prediction > 0) == (y > 0))),
    }


@dataclass(frozen=True)
class RobustTargetScaler:
    """Train-only robust conditioning for small financial-return targets."""

    center: float
    scale: float
    floor: float

    @classmethod
    def fit(cls, values: np.ndarray, *, floor: float) -> "RobustTargetScaler":
        y = np.asarray(values, dtype=float)
        finite = y[np.isfinite(y)]
        if not len(finite):
            raise ValueError("Cannot fit target scaler without finite targets")
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center)))
        scale = max(1.4826 * mad, float(np.std(finite)), floor)
        return cls(center=center, scale=scale, floor=floor)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.center) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * self.scale + self.center

    def to_dict(self) -> dict[str, float]:
        return {"center": self.center, "scale": self.scale, "floor": self.floor}


def binary_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-7, 1.0 - 1e-7)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else 0.5
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "roc_auc": auc,
        "calibration_ece": expected_calibration_error(y, p),
        "accuracy": float(np.mean((p >= 0.5) == y)),
    }


@dataclass
class ProbabilityCalibrator:
    method: str
    model: LogisticRegression | None = None

    def fit(self, probability: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=int)
        if self.method == "none" or len(np.unique(y)) < 2:
            self.model = None
            return self
        if self.method != "platt":
            raise ValueError(f"Unsupported calibration method: {self.method}")
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        self.model = LogisticRegression(C=1e6, solver="lbfgs", random_state=0)
        self.model.fit(logits, y)
        return self

    def predict(self, probability: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1.0 - 1e-6)
        if self.model is None:
            return p
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return self.model.predict_proba(logits)[:, 1]


@dataclass(frozen=True)
class ResidualUncertainty:
    residual_std: float
    reference_volatility: float
    floor: float
    feature_name: str

    @classmethod
    def from_validation(
        cls,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        volatility: np.ndarray,
        *,
        floor: float,
        feature_name: str,
    ) -> "ResidualUncertainty":
        residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
        robust_std = float(np.sqrt(np.mean(np.square(residual))))
        finite_vol = np.asarray(volatility, dtype=float)
        finite_vol = finite_vol[np.isfinite(finite_vol) & (finite_vol > 0)]
        reference = float(np.median(finite_vol)) if len(finite_vol) else 1.0
        return cls(max(robust_std, floor), max(reference, floor), floor, feature_name)

    def predict(self, volatility: np.ndarray) -> np.ndarray:
        values = np.asarray(volatility, dtype=float)
        ratio = np.where(np.isfinite(values), values / self.reference_volatility, 1.0)
        return np.maximum(self.residual_std * np.clip(ratio, 0.5, 3.0), self.floor)
