"""Two-factor safety interlock for all future model fitting entrypoints."""

from __future__ import annotations

from core.training.types import TrainingAuthorization


class TrainingDisabledError(RuntimeError):
    """Raised before a trainer can be invoked without explicit authorization."""


def assert_training_authorized(
    authorization: TrainingAuthorization,
    *,
    execute_requested: bool,
    requested_stage: str,
    plan_sha256: str,
    requested_jobs: int,
) -> None:
    if not execute_requested:
        raise TrainingDisabledError("Execution flag missing; use preflight/dry-run only")
    if not authorization.enabled:
        raise TrainingDisabledError(
            "Training is locked in config/training_authorization.yaml pending user review"
        )
    if not authorization.approval_reference:
        raise TrainingDisabledError("An approval_reference is required before training")
    if authorization.stage != requested_stage:
        raise TrainingDisabledError(
            f"Approval scope is {authorization.stage!r}, not {requested_stage!r}"
        )
    if authorization.approved_plan_sha256 != plan_sha256:
        raise TrainingDisabledError("Approved plan hash does not match current plan")
    if requested_jobs < 1 or requested_jobs > authorization.maximum_jobs:
        raise TrainingDisabledError("Requested job count exceeds approved maximum")
    if requested_stage == "final_holdout_once" and not authorization.allow_final_holdout:
        raise TrainingDisabledError("Final holdout requires a separate explicit approval")
