"""Local native-runtime latency and failure-rate audit; never sends orders."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from core.serving.native_tree import NativeTreeRuntime


def run_load_audit(
    runtime: NativeTreeRuntime,
    feature_rows: list[dict[str, float | None]],
    *,
    iterations: int,
    warmup: int,
    p95_target_ms: float,
) -> dict[str, object]:
    if not feature_rows or iterations < 1 or warmup < 0:
        raise ValueError("Invalid load-audit inputs")
    for index in range(warmup):
        runtime.predict(feature_rows[index % len(feature_rows)])
    latencies = []
    errors = 0
    started = time.perf_counter()
    for index in range(iterations):
        before = time.perf_counter()
        try:
            runtime.predict(feature_rows[index % len(feature_rows)])
        except Exception:
            errors += 1
        latencies.append((time.perf_counter() - before) * 1000.0)
    elapsed = time.perf_counter() - started
    values = np.asarray(latencies)
    p95 = float(np.percentile(values, 95))
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "iterations": iterations,
        "warmup": warmup,
        "latency_ms": {
            "p50": float(np.percentile(values, 50)),
            "p95": p95,
            "p99": float(np.percentile(values, 99)),
            "maximum": float(values.max()),
        },
        "throughput_predictions_per_second": float(iterations / max(elapsed, 1e-12)),
        "errors": errors,
        "error_rate": float(errors / iterations),
        "p95_target_ms": p95_target_ms,
        "load_gate_pass": bool(errors == 0 and p95 <= p95_target_ms),
        "broker_execution_enabled": False,
        "sealed_final_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--panel", default="data/processed/research_panel.parquet")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--p95-target-ms", type=float, default=200.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runtime = NativeTreeRuntime.from_registry(args.registry, allow_candidate=True)
    panel = pd.read_parquet(args.panel, columns=[*runtime.features])
    sample = panel.tail(256).replace({np.nan: None}).to_dict(orient="records")
    report = run_load_audit(
        runtime,
        sample,
        iterations=args.iterations,
        warmup=args.warmup,
        p95_target_ms=args.p95_target_ms,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "load_gate_pass": report["load_gate_pass"], **report["latency_ms"]}, indent=2))


if __name__ == "__main__":
    main()
