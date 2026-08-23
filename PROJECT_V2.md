# QuantAI V2 — Agent and Contributor Map

Read this file before changing any V2 code. Read `PROJECT.md` for the frozen V1
contracts and verified terminal decision.

## Mission

QuantAI V2 tests whether point-in-time fundamentals, filing events, compact market
features and cross-sectional transforms can predict residual or relative US-equity
returns after costs and risk controls.

V2 is not an attempt to rescue V1. V1 remains a reproducible negative-alpha baseline:

```text
V1 status   = RESEARCH_READY
V1 decision = stop_promotion_current_model_data_contract
```

## Current status

```text
phase                       = V2_PHASE_1_INGESTION_READY_SOURCE_BLOCKED
training_enabled            = false
time_final_v2_created       = false
time_final_v1_accessed      = false
router_training_allowed     = false
deep_training_allowed       = false
rl_training_allowed         = false
commercial_data_license     = BLOCKED
```

The selected primary source requires a user-provided `SHARADAR_API_KEY`; SEC verification
requires a policy-compliant `SEC_USER_AGENT` containing a contact email. Credentials, raw
data, processed panels and sealed data must never be committed.

## Namespace

- `config/v2/`: isolated source, feature, target, split, model, portfolio and gate configs.
- `core/v2/data/contracts.py`: typed source/data contract loader.
- `core/v2/data/availability.py`: conservative release availability and PIT joins.
- `core/v2/data/providers/sharadar.py`: authenticated immutable bulk downloader.
- `core/v2/data/providers/sec.py`: bounded SEC submissions/company-facts adapter.
- `core/v2/data/providers/cboe.py`: bounded Cboe VIX-history adapter.
- `core/v2/data/snapshots.py`: redacted, checksum-addressed immutable snapshot manifests.
- `core/v2/data/schemas.py`: provider-table schema and severe-quality gates.
- `core/v2/data/download_gate.py`: exact provider/table/request two-factor download interlock.
- `core/v2/data/source_audit.py`: no-network Phase-1 readiness report.
- `core/v2/targets.py`: execution-aligned h20/h60 and relative-return targets.
- `core/v2/features/cross_sectional.py`: date-local ranks and winsorized z-scores.
- `tests/v2/`: V2-specific contract and adversarial tests.
- `reports/data_audit/v2_source_readiness.json`: machine-readable current source status.

## Non-negotiable V2 contracts

1. A date-only filing becomes usable on the next trading session.
2. Only as-reported `ARQ`, `ARY`, and `ART` fundamentals are eligible for backtests.
3. Most-recent/restated dimensions are prohibited as model features.
4. Historical membership and permanent security identity are required.
5. Current sector metadata must not be projected backward through history.
6. Cross-sectional transforms are calculated within a single decision date.
7. Purge equals the target horizon; embargo is separate.
8. `time_final_v2` is physically isolated before model research and needs separate access
   authorization after every research and financial contract is frozen.
9. Raw licensed data is local-only. Public artifacts may contain non-reconstructable
   derived metrics, checksums and model outputs only.
10. Router, deep learning and RL remain locked until their explicit evidence gates pass.

## Safe commands

```powershell
# No network, no training
python -m core.v2.data.source_audit
python -m pytest tests/v2 -q

# Full regression verification
python -m pytest -q
python -m compileall -q core
```

Do not run a V2 download until both the source config and
`config/v2/data_download_authorization.yaml` are explicitly enabled for an exact provider,
table, request count and response-size limit under an approved Phase-1 sample contract.
Do not create or inspect `time_final_v2` during Phase 1.
