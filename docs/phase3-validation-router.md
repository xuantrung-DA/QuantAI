# Phase 3 — Leakage-safe validation and learned-router contracts

Status: **implemented as infrastructure; awaiting review**. No prediction expert or
learned router has been trained in this phase.

## Outcome

```text
Point-in-time panel
    -> purged + embargoed time folds
    -> whole-asset holdout folds
    -> OOF expert predictions/losses (future training run)
    -> conditional expert-loss predictor (future artifact)
    -> cost-aware top-1 hard route
    -> load only the selected expert
```

The router does **not** run all five experts online. All experts will only be evaluated
offline inside training folds to create OOF loss labels. Production routing uses the
cheap context from Phase 2 to estimate which single eligible expert should run.

## Validation contracts

`PurgedWalkForwardSplitter` splits unique trading dates rather than panel rows.

- Train, validation, and test remain chronological.
- The final `purge_horizon` observations are removed before the next partition so an
  executable label cannot cross its boundary.
- A separate embargo gap is enforced after train and validation.
- Expanding and bounded rolling train windows are supported.

`AssetHoldoutSplitter` holds out complete symbols. It can also hold out complete groups
so no member of that group enters training. Time and asset folds are independent and
will be crossed during the later expert-training run.

## OOF store

`OOFPredictionStore` validates and atomically stores one row per
`as_of × symbol × horizon × pseudo_age × model × time_fold × asset_fold`.

Each record contains prediction, realized target, Huber/Brier losses, uncertainty,
latency, compute cost, model/data/feature versions, training-universe hash, and
`trained_until`. The training timestamp must be strictly earlier than prediction time.
Duplicate keys, invalid probabilities, non-finite values, and incomplete lineage fail
before a Parquet file is committed.

## Learned hard router

`RouterContextEncoder` flattens Phase-2 posterior estimates into mean, posterior standard
deviation, effective sample size, own-data weight, missing flag, history age, horizon,
and OOD score. Symbol remains audit identity and is prohibited from the model features.

The future performance model estimates conditional loss and uncertainty for every
eligible expert. Selection minimizes:

```text
expected loss + uncertainty penalty + latency cost + compute cost + switching cost
```

Hysteresis prevents switching for trivial expected gains. High OOD context takes a
configured robust fallback path without invoking the learned artifact. Confidence is an
uncalibrated score-margin diagnostic, not a probability.

`UnfittedPerformancePredictor` deliberately raises an error. Configuration remains
`enabled: false` and `training_deferred: true` until model training is authorized.

## Audit

```powershell
python -m core.validation.phase3_audit
python -m pytest -q
```

The audit uses real panel dates/symbols for fold invariants, then only mock predictions
for OOF schema and routing checks. Outputs are `reports/router/phase3_split_audit.csv`
and `reports/router/phase3_summary.json`.

Acceptance requires zero time leakage, zero asset overlap, complete holdout coverage,
valid mock OOF lineage, zero expert loads while routing, and explicit confirmation that
no training occurred.
