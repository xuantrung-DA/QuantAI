# Tree training readiness and execution runbook

The first executable model stage is XGBoost/LightGBM. The complete path is implemented,
but authorization remains locked and no estimator has been fit on the project dataset.
Deep experts, learned routing and RL remain later, separately reviewed stages.

## Frozen contracts

- Panel checksum must match `data/processed/feature_manifest.json`.
- The 122-feature contract excludes all targets, `log_price`, and `asset_age_days`.
- Targets are executable open-next-day to close-at-horizon returns and buffered UP labels
  for horizons 1, 5, and 20.
- Each OOF job trains on known symbols, validates on later dates for the same training
  universe, and tests on later dates containing only whole held-out symbols.
- Research folds are `time_044` through `time_054`; `time_final` is anchored to the newest
  126 trading dates ending 2026-08-18 and remains sealed.
- Approval state lives in `config/training_authorization.yaml`, outside immutable experiment
  config. Changing authorization therefore cannot alter job IDs or the plan hash.

## Safe commands before approval

```powershell
python -m core.training.preflight
python -m core.training.readiness
python -m core.training.runner --stage tree_pilot
pytest -q
```

These commands inspect/materialize data, instantiate estimator classes and exercise the
entire artifact/ledger/OOF path with fake predictions. They do not call an estimator
`.fit()`. A successful readiness report has status `TRAIN_READY_LOCKED`, with both
`training_invoked: false` and `estimators_fit: 0`.

## Exact approval contract

After reviewing `reports/pre_training/train_readiness_report.json`, an approval for the
pilot changes only `config/training_authorization.yaml`:

```yaml
enabled: true
stage: tree_pilot
approval_reference: <explicit review reference>
approved_plan_sha256: <exact hash from readiness report>
maximum_jobs: 12
allow_final_holdout: false
```

All fields are enforced. A different source/config/data snapshot changes `plan_sha256` and
invalidates approval. `tree_oof` cannot run under a `tree_pilot` approval, and the final
holdout has an additional independent lock.

Only after that explicit approval is the fitting command allowed:

```powershell
python -m core.training.runner --stage tree_pilot --execute
```

## Pilot execution behavior

The pilot contains 12 jobs: two models × regression/binary × three horizons on
`time_054 × asset_000`.

1. Materialize train/validation/test rows and recheck time/asset invariants.
2. Fit XGBoost or LightGBM with deterministic per-job seed and validation early stopping.
3. Fit Platt calibration using validation predictions only.
4. Estimate return uncertainty from validation residuals and scale it by current
   `volatility_20`.
5. Atomically write model bundle, test predictions, metrics, baselines and full lineage.
6. Persist job state in a WAL-mode SQLite ledger. Completed checksum-valid jobs are skipped
   on resume; failures are retried once and remain auditable.
7. Pair regression and binary artifacts into six standardized OOF partitions, then validate
   unique keys, finite values, probability bounds and `trained_until < as_of`.
8. Produce a stage report comparing each metric with its naive baseline. Promotion remains
   manual and `auto_promoted` is always false.

Artifacts are partitioned below `artifacts/training/<plan>/` and
`artifacts/oof/<plan>/`. Review reports are written below `reports/training/<plan>/`.
Intermediate tree weights are retained for reproducibility; the current storage audit has
enough headroom for the planned tree artifacts.

## Review after the pilot

Inspect wall time, peak resource use, all fold manifests, OOF coverage, calibration and
baseline comparisons. Approval of the pilot does not authorize the 660-job tree OOF stage,
deep models, router training, RL training, live orders or final-holdout evaluation.

Optuna is optional until hyperparameter search. cvxpy and Stable-Baselines3 are later-stage
risk/RL dependencies and do not block the tree pilot.
