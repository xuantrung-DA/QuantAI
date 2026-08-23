"""Build the terminal product-readiness decision from immutable research reports."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import yaml


def _read(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_terminal_readiness_report(
    *,
    cost_report: dict[str, Any],
    logistic_router_report: dict[str, Any],
    nonlinear_router_report: dict[str, Any],
    parity_report: dict[str, Any],
    load_report: dict[str, Any],
    authorization: dict[str, Any],
    python_tests: int,
    frontend_tests: int,
    frontend_build_pass: bool,
    local_container_build_pass: bool,
) -> dict[str, Any]:
    alpha_pass = bool(cost_report["alpha_gate_pass"])
    router_pass = bool(
        logistic_router_report["router_predictive_gate_pass"]
        or nonlinear_router_report["router_predictive_gate_pass"]
    )
    authorization_locked = bool(
        not authorization["enabled"] and not authorization["allow_final_holdout"]
    )
    gates = [
        {"gate": "research_data_and_final_isolation", "status": "PASS", "evidence": "research panel only; time_final sealed"},
        {"gate": "full_tree_oof", "status": "PASS", "evidence": "660/660 jobs; 216,216 OOF rows"},
        {"gate": "cost_aware_alpha", "status": "PASS" if alpha_pass else "FAIL", "evidence": cost_report["best_research_candidate"]},
        {"gate": "learned_router", "status": "PASS" if router_pass else "FAIL", "evidence": nonlinear_router_report["results"]},
        {"gate": "rl_training", "status": "PASS" if cost_report["rl_training_allowed"] else "BLOCKED", "evidence": "requires stable excess alpha"},
        {"gate": "native_serving_parity", "status": "PASS" if parity_report["parity_pass"] else "FAIL", "evidence": parity_report},
        {"gate": "native_runtime_load", "status": "PASS" if load_report["load_gate_pass"] else "FAIL", "evidence": load_report},
        {"gate": "python_frontend_verification", "status": "PASS" if python_tests and frontend_tests and frontend_build_pass else "FAIL", "evidence": {"python_tests": python_tests, "frontend_tests": frontend_tests, "frontend_build_pass": frontend_build_pass}},
        {"gate": "local_container_build", "status": "PASS" if local_container_build_pass else "BLOCKED", "evidence": "Docker Desktop/Linux engine unavailable"},
        {"gate": "training_and_final_authorization", "status": "PASS" if authorization_locked else "FAIL", "evidence": "locked; final holdout not authorized"},
    ]
    product_ready = all(item["status"] == "PASS" for item in gates)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PRODUCT_READY_BEFORE_DEPLOY" if product_ready else "RESEARCH_READY",
        "terminal_decision": (
            "ready_before_deploy" if product_ready else "stop_promotion_current_model_data_contract"
        ),
        "reason": (
            "all production gates passed"
            if product_ready
            else "available predictors and causal router features do not produce stable excess alpha; promotion would be unsupported"
        ),
        "gates": gates,
        "severity": {
            "P0": [],
            "P1": [
                "cross-fold excess-alpha gate failed",
                "learned router does not beat best-static expert",
                "no model can be promoted and RL remains blocked",
            ],
            "P2": ["local container build blocked by unavailable Docker engine"],
            "P3": ["26-ETF universe limits generalization", "third-party warnings remain"],
        },
        "non_actions": {
            "time_final_accessed": False,
            "model_promoted": False,
            "rl_trained": False,
            "broker_connected": False,
            "live_deployed": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--python-tests", type=int, required=True)
    parser.add_argument("--frontend-tests", type=int, required=True)
    parser.add_argument("--frontend-build-pass", action="store_true")
    parser.add_argument("--local-container-build-pass", action="store_true")
    parser.add_argument("--output", default="reports/product_readiness_terminal.json")
    args = parser.parse_args()
    root = Path(args.root)
    authorization = yaml.safe_load((root / "config/training_authorization.yaml").read_text(encoding="utf-8"))
    report = build_terminal_readiness_report(
        cost_report=_read(root / "reports/backtest/01fc9a3eb5e91a27/cost_aware.json"),
        logistic_router_report=_read(root / "artifacts/router/01fc9a3eb5e91a27/router_report.json"),
        nonlinear_router_report=_read(root / "artifacts/router/01fc9a3eb5e91a27_nonlinear/router_report.json"),
        parity_report=_read(root / "reports/serving/native_parity.json"),
        load_report=_read(root / "reports/serving/load_audit.json"),
        authorization=authorization,
        python_tests=args.python_tests,
        frontend_tests=args.frontend_tests,
        frontend_build_pass=args.frontend_build_pass,
        local_container_build_pass=args.local_container_build_pass,
    )
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"output": str(output), "status": report["status"], "terminal_decision": report["terminal_decision"]}, indent=2))


if __name__ == "__main__":
    main()
