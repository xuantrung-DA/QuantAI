"""FastAPI control plane; intentionally contains no live broker endpoints."""

from __future__ import annotations

import json
from functools import lru_cache
import hmac
import logging
import os
from pathlib import Path
import time
import uuid
from typing import Any
from datetime import datetime, timezone
from collections import defaultdict, deque
from threading import Lock

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field
import yaml

from core.config import resolve_path
from core.serving.registry import ServingRegistryError, load_active_registry
from core.serving.native_tree import NativeTreeRuntime
from core.training.types import load_training_authorization, load_training_config


LOGGER = logging.getLogger("quantai.api")
COUNTERS = {"requests": 0, "errors": 0, "prediction_unavailable": 0}
RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
RATE_LOCK = Lock()


class PredictionRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=16, pattern=r"^[A-Za-z0-9.\-]+$")
    horizon: int = Field(default=1, ge=1, le=20)
    as_of: datetime | None = None
    features: dict[str, float | None] = Field(default_factory=dict, max_length=256)


@lru_cache(maxsize=4)
def _native_runtime(registry_path: str, registry_mtime_ns: int) -> NativeTreeRuntime:
    del registry_mtime_ns
    return NativeTreeRuntime.from_registry(registry_path)


def _serving_config() -> dict[str, Any]:
    path = resolve_path(os.environ.get("QUANTAI_SERVING_CONFIG", "config/serving.yaml"))
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config.get("broker_execution_enabled"):
        raise RuntimeError("Broker execution must remain disabled in this release")
    if config.get("environment") == "production" and not config.get("require_api_key"):
        raise RuntimeError("Production API must require an API key")
    return config


def _authorize(x_api_key: str | None = Header(default=None)) -> None:
    config = _serving_config()
    if not config.get("require_api_key", False):
        return
    variable = str(config["api_key_environment_variable"])
    expected = os.environ.get(variable)
    if not expected or x_api_key is None or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


def create_app() -> FastAPI:
    config = _serving_config()
    app = FastAPI(
        title="QuantAI Research API",
        version="0.1.0",
        docs_url="/docs" if config["environment"] == "local_research" else None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config["allowed_origins"]),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(config.get("allowed_hosts", ["localhost", "127.0.0.1", "testserver"])),
    )

    @app.middleware("http")
    async def request_contract(request: Request, call_next):
        supplied_request_id = request.headers.get("X-Request-ID")
        request_id = supplied_request_id if supplied_request_id and len(supplied_request_id) <= 128 else str(uuid.uuid4())
        content_length = int(request.headers.get("content-length", "0") or 0)
        if content_length > int(config["maximum_request_bytes"]):
            return Response(status_code=413, headers={"X-Request-ID": request_id})
        if request.url.path not in {"/health/live", "/health/ready", "/metrics"}:
            identity = request.headers.get("X-API-Key") or (request.client.host if request.client else "unknown")
            now = time.monotonic()
            limit = int(config.get("requests_per_minute", 120))
            with RATE_LOCK:
                bucket = RATE_BUCKETS[identity]
                while bucket and bucket[0] <= now - 60.0:
                    bucket.popleft()
                if len(bucket) >= limit:
                    return Response(status_code=429, headers={"X-Request-ID": request_id, "Retry-After": "60"})
                bucket.append(now)
        started = time.perf_counter()
        COUNTERS["requests"] += 1
        try:
            response = await call_next(request)
        except Exception:
            COUNTERS["errors"] += 1
            LOGGER.exception("unhandled_request_error", extra={"request_id": request_id})
            raise
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        LOGGER.info(
            "request_complete",
            extra={
                "request_id": request_id,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )
        return response

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "live", "mode": "research_read_only"}

    @app.get("/health/ready")
    def ready() -> Response:
        training = load_training_config()
        authorization = load_training_authorization(training.authorization_path)
        registry_error = None
        try:
            registry_path = resolve_path(config["active_model_registry"])
            load_active_registry(registry_path)
            _native_runtime(str(registry_path), registry_path.stat().st_mtime_ns)
        except ServingRegistryError as exc:
            registry_error = str(exc)
        payload = {
            "status": "ready" if registry_error is None else "not_ready",
            "training_authorization_locked": not authorization.enabled,
            "prediction_enabled": bool(config["prediction_enabled"]),
            "broker_execution_enabled": False,
            "registry_error": registry_error,
        }
        code = 200 if registry_error is None and config["prediction_enabled"] else 503
        return Response(
            content=json.dumps(payload), status_code=code, media_type="application/json"
        )

    @app.get("/v1/system/status", dependencies=[Depends(_authorize)])
    def system_status() -> dict[str, Any]:
        registry_status = "unavailable"
        registry_version = None
        try:
            registry = load_active_registry(resolve_path(config["active_model_registry"]))
            registry_status = "active"
            registry_version = registry.get("version")
        except ServingRegistryError:
            pass
        return {
            "status": "operational_research" if registry_status == "active" else "research_no_promoted_model",
            "data_mode": "research",
            "registry_status": registry_status,
            "registry_version": registry_version,
            "time_final_accessed": False,
            "performance_data": "artifact_backed_research_only",
            "frontend_simulation_must_be_labeled": True,
        }

    @app.post("/v1/predict", dependencies=[Depends(_authorize)])
    def predict(payload: PredictionRequest, request: Request) -> dict[str, Any]:
        if not config["prediction_enabled"]:
            COUNTERS["prediction_unavailable"] += 1
            raise HTTPException(status_code=503, detail="No model promoted for serving")
        registry_path = resolve_path(config["active_model_registry"])
        registry = load_active_registry(registry_path)
        runtime = _native_runtime(str(registry_path), registry_path.stat().st_mtime_ns)
        if payload.as_of is None:
            raise HTTPException(status_code=422, detail="as_of is required for causal prediction")
        if payload.horizon != runtime.horizon:
            raise HTTPException(status_code=422, detail="requested horizon is not served")
        supported = set(runtime.metadata.get("supported_symbols", []))
        if supported and payload.symbol.upper() not in supported:
            raise HTTPException(status_code=422, detail="symbol is outside artifact contract")
        as_of = payload.as_of
        trained_until = datetime.fromisoformat(runtime.metadata["trained_until"])
        if as_of.tzinfo is not None and trained_until.tzinfo is None:
            trained_until = trained_until.replace(tzinfo=timezone.utc)
        elif as_of.tzinfo is None and trained_until.tzinfo is not None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        if as_of <= trained_until:
            raise HTTPException(status_code=422, detail="as_of must be later than trained_until")
        try:
            prediction = runtime.predict(payload.features)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "request_id": request.headers.get("X-Request-ID"),
            "symbol": payload.symbol.upper(),
            "as_of": payload.as_of.isoformat(),
            **prediction.__dict__,
            "registry_version": registry["version"],
            "execution_enabled": False,
            "performance_claim_status": "research_model_output",
        }

    @app.get("/metrics")
    def metrics() -> Response:
        body = "\n".join(
            f"quantai_api_{name}_total {value}" for name, value in sorted(COUNTERS.items())
        ) + "\n"
        return Response(content=body, media_type="text/plain; version=0.0.4")

    return app


app = create_app()
