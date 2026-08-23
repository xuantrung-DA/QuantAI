"""Configuration loading and path resolution for QuantAI."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline.yaml"


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "raw_market": "data/raw/market",
        "raw_macro": "data/raw/macro",
        "processed": "data/processed",
        "reports": "reports/eda",
    },
    "data": {
        "start_date": None,
        "end_date": None,
        "min_history": 252,
    },
    "features": {
        "return_windows": [1, 2, 5, 10, 20, 60],
        "rolling_windows": [10, 20, 60],
        "trend_windows": [20, 60],
        "ema_spans": [10, 20, 50],
        "rsi_window": 14,
        "atr_window": 14,
        "beta_window": 60,
        "annualization": 252,
        "cross_sectional_columns": [
            "log_return_1",
            "momentum_20",
            "volatility_20",
            "volume_zscore_20",
        ],
    },
    "labels": {
        "horizons": [1, 5, 20],
        "cost_buffer_bps": 10.0,
    },
    "macro": {
        "publication_lags_business_days": {
            "VIXCLS": 0,
            "DFF": 1,
            "DGS2": 1,
            "DGS10": 1,
            "T10Y2Y": 1,
            "BAA10Y": 1,
            "DTWEXBGS": 1,
        }
    },
    "eda": {
        "selected_symbols": ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "HYG"],
        "correlation_window_years": 5,
        "top_missing_features": 30,
    },
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = resolve_path(path or DEFAULT_CONFIG_PATH)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    config = _merge(DEFAULT_CONFIG, loaded)
    config["config_path"] = str(config_path)
    config["project_root"] = str(PROJECT_ROOT)
    config["resolved_paths"] = {
        key: str(resolve_path(value)) for key, value in config["paths"].items()
    }
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    horizons = config["labels"]["horizons"]
    if not horizons or any(int(value) <= 0 for value in horizons):
        raise ValueError("labels.horizons must contain positive integers")
    return_windows = config["features"]["return_windows"]
    if not return_windows or any(int(value) < 1 for value in return_windows):
        raise ValueError("features.return_windows must contain positive integers")
    for key in ("rolling_windows", "trend_windows", "ema_spans"):
        values = config["features"][key]
        if not values or any(int(value) <= 1 for value in values):
            raise ValueError(f"features.{key} must contain integers greater than one")
    if config["data"]["min_history"] < 2:
        raise ValueError("data.min_history must be at least two")
