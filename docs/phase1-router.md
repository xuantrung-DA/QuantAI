# Phase 1 acceptance — Router foundation

Status: **complete; Phase 2 execution authorized by the user**.

Phase 1 establishes routing contracts and enforces route-before-load behavior.
It deliberately contains no peer transfer, learned routing or production model
artifacts; those belong to later phases.

## Implemented scope

- Immutable `ExpertSpec`, input and prediction contracts.
- YAML-backed specs for XGBoost, LightGBM, TCN, LSTM and Transformer.
- Thread-safe lazy `ExpertRegistry` using model factories.
- Deterministic eligibility checks for history, required features, horizon,
  quality, latency, compute budget, enabled state and training date.
- Cost-aware rule-based top-1 selection with explicit fallback reporting.
- Causal `PanelFeatureProvider` that never returns data later than `as_of`.
- `PredictionOrchestrator` that routes and validates features before loading the
  selected expert factory.
- Prediction contract validation and pluggable in-memory/JSONL audit sinks.

## Runtime sequence

```text
PredictionQuery
    ↓
FeatureProvider.describe(as_of)
    ↓
EligibilityFilter (spec metadata only)
    ↓
RuleBasedSelectionPolicy
    ↓
RoutingDecision: exactly one model_id or no prediction
    ↓
FeatureProvider.get_view(selected requirements)
    ↓
ExpertRegistry.load(selected model only)
    ↓
Selected expert.predict
    ↓
Contract validation + audit record
```

## Configuration safety

All five planned experts in `config/router.yaml` are currently marked
`enabled: false`. This is intentional: a model becomes eligible only after a
validated artifact factory and real version/training date are registered.
Latency and compute values in the file are initial research estimates, not
benchmarks.

## Example assembly

```python
settings, specs = load_router_config("config/router.yaml")

registry = ExpertRegistry()
registry.register(validated_spec, validated_model_factory)

router = UnifiedRouter(
    registry=registry,
    eligibility_filter=EligibilityFilter(),
    selection_policy=RuleBasedSelectionPolicy(
        preferred_models=settings.preferred_models,
        latency_weight=settings.latency_weight,
        compute_weight=settings.compute_weight,
    ),
)

orchestrator = PredictionOrchestrator(
    registry=registry,
    router=router,
    feature_provider=PanelFeatureProvider(panel, feature_columns),
)

outcome = orchestrator.predict(
    PredictionQuery("SPY", pd.Timestamp("2026-08-18"), horizon=5)
)
```

## Verification evidence

Run:

```powershell
python -m pytest -q
```

Current result: `13 passed`.

The integration smoke test used the real processed panel with five mock expert
factories. The router selected LightGBM and produced:

```text
loaded factories:     lightgbm only
prediction calls:     lightgbm only
xgboost/tcn/lstm/transformer calls: 0
audit records:        1
```

Covered failure modes include:

- unknown ticker and insufficient history;
- missing required features;
- unsupported latency/compute budgets;
- future observations in a feature view;
- duplicate registry IDs;
- expert output with the wrong model identity;
- disabled or ineligible experts;
- fallback selection when the preferred model is unavailable.

## Acceptance checklist

- [x] Router can inspect five expert specs without loading five models.
- [x] Only the selected expert factory is invoked.
- [x] Unknown ticker produces an audited no-prediction outcome rather than a
      random model call.
- [x] Selection and rejection reasons are explicit.
- [x] Feature access is bounded by `as_of`.
- [x] Prediction lineage contains model ID/version and training cutoff.
- [x] Components can be unit-tested independently.

## Deferred to Phase 2+

- Point-in-time asset metadata and cross-sectional embeddings.
- Hierarchical peer priors.
- Empirical-Bayes feature shrinkage and posterior uncertainty.
- OOD distance for unseen assets.
- Pseudo-IPO history truncation.
- OOF expert loss prediction, learned selection and hysteresis.
- Risk/RL integration.
