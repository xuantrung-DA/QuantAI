"""Training entrypoint with dry-run default and a mandatory safety interlock."""

from __future__ import annotations

import argparse
import json
import sys

from core.training.gate import assert_training_authorized
from core.training.artifacts import ArtifactStore
from core.training.context import load_training_panel, prepare_training_plan
from core.training.data import build_training_request, materialize_fold_data
from core.training.ledger import JobLedger
from core.training.oof import TreeOOFAssembler
from core.training.preflight import run_preflight
from core.training.reporting import build_stage_report
from core.training.tree import TreeExpertTrainer
from core.training.types import load_training_authorization, load_training_config


SUPPORTED_STAGES = ("tree_pilot", "tree_expanded", "tree_oof")


def select_stage_jobs(plan, stage: str, settings=None):
    if stage == "tree_pilot":
        return plan.pilot_jobs
    if stage == "tree_expanded":
        settings = settings or load_training_config()
        research_ids = {
            fold.fold_id
            for fold in plan.research_time_folds[-settings.expanded_time_folds :]
        }
        asset_ids = {
            fold.fold_id for fold in plan.asset_folds[: settings.expanded_asset_folds]
        }
        return tuple(
            job
            for job in plan.jobs
            if job.family == "tree"
            and job.time_fold_id in research_ids
            and job.asset_fold_id in asset_ids
        )
    if stage == "tree_oof":
        return tuple(job for job in plan.jobs if job.family == "tree")
    raise ValueError(f"Stage is not executable yet: {stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/training.yaml")
    parser.add_argument("--stage", choices=SUPPORTED_STAGES, default="tree_pilot")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Request fitting; still blocked unless config approval gate is enabled.",
    )
    args = parser.parse_args()
    settings = load_training_config(args.config)
    plan = prepare_training_plan(settings)
    jobs = select_stage_jobs(plan, args.stage, settings)
    if not args.execute:
        report = run_preflight(settings, write_reports=True)
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "stage": args.stage,
                    "jobs": len(jobs),
                    "plan_sha256": plan.plan_sha256,
                    "training_invoked": False,
                },
                indent=2,
            )
        )
        return

    authorization = load_training_authorization(settings.authorization_path)
    try:
        assert_training_authorized(
            authorization,
            execute_requested=True,
            requested_stage=args.stage,
            plan_sha256=plan.plan_sha256,
            requested_jobs=len(jobs),
        )
    except Exception as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    preflight = run_preflight(settings, write_reports=True)
    if preflight["failures"]:
        raise RuntimeError(f"Preflight failed: {preflight['failures']}")
    panel = load_training_panel(settings, plan)
    artifact_store = ArtifactStore(settings.artifact_root)
    ledger_path = settings.artifact_root / plan.plan_sha256[:16] / "job_ledger.sqlite"
    ledger = JobLedger(ledger_path)
    trainer = TreeExpertTrainer(settings)
    try:
        ledger.register(jobs, plan.plan_sha256, args.stage)
        for job in jobs:
            if artifact_store.is_complete(plan, job.run_id):
                manifest = json.loads(
                    (artifact_store.job_path(plan, job.run_id) / "manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                ledger.complete(job.run_id, manifest["artifact_sha256"])
                continue
            while ledger.attempts(job.run_id) <= settings.max_retries:
                ledger.begin(job.run_id)
                try:
                    request = build_training_request(job, plan, settings)
                    fold_data = materialize_fold_data(panel, request)
                    output = trainer.fit(request, fold_data)
                    result = artifact_store.write_tree(request, output, plan)
                    ledger.complete(job.run_id, str(result.artifact_sha256))
                    break
                except Exception as exc:
                    ledger.fail(job.run_id, f"{type(exc).__name__}: {exc}")
                    if ledger.attempts(job.run_id) > settings.max_retries:
                        raise
        assembler = TreeOOFAssembler(settings.oof_root)
        oof = assembler.assemble(plan, jobs, artifact_store)
        final_manifest = assembler.finalize(plan, jobs)
        stage_report = build_stage_report(
            stage=args.stage,
            plan=plan,
            jobs=jobs,
            artifact_store=artifact_store,
            output_root=settings.report_root.parent / "training",
        )
        print(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "stage": args.stage,
                    "ledger": ledger.summary(jobs),
                    "oof": oof,
                    "oof_manifest": final_manifest,
                    "stage_report": stage_report,
                },
                indent=2,
                default=str,
            )
        )
    finally:
        ledger.close()


if __name__ == "__main__":
    main()
