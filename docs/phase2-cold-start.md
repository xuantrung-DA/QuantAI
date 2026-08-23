# Phase 2 acceptance — Cold-start context

Status: **implemented; awaiting user acceptance**.

Phase 2 converts a short or unseen asset history into a reliability-aware router
context. It does not train an expert or learned router.

## Implemented scope

- Point-in-time metadata store with interval-overlap validation.
- Metadata coverage for all 26 Phase-1 ETFs.
- Causal short-history features computed from the visible target slice only.
- Feature-specific effective sample sizes and minimum observation rules.
- Cross-sectional embedding with categorical unknowns, robust numerical scaling
  and explicit missing indicators.
- Hierarchical peer selection: sector → asset/region → asset class → global.
- Mandatory target exclusion from its own peer set.
- Distance/metadata based OOD score.
- Weighted empirical peer priors with variance floors.
- Feature-specific empirical-Bayes shrinkage returning posterior mean, standard
  deviation, own weight, effective sample size and missing mask.
- Pseudo-IPO simulation at 5/10/20/40/60/120/252 observations.
- Reproducible real-data audit CLI and cached causal peer snapshots.

## Runtime sequence

```text
symbol + as_of + visible_days
    ↓
PointInTimeMetadataStore
    ↓
ColdStartFeatureExtractor(target slice only)
    ↓
Build mature peer profiles at the same as_of
    ↓
HierarchicalPeerSelector + CrossSectionalEmbedder
    ↓
PeerPriorBuilder
    ↓
ReliabilityAwareFeatureEstimator
    ↓
FeaturePosterior
```

The posterior is the input intended for the Phase-3 pooled router. It contains
ten values, but also ten uncertainties/effective sample sizes/missing flags; the
router will therefore be able to distinguish an observed value from a heavily
shrunk estimate with the same numerical mean.

## Cold-start features

- 20/60-day annualized volatility.
- 20-day annualized trend slope and trend R².
- 20-day momentum.
- Median log dollar volume.
- Amihud liquidity proxy.
- 60-day beta/correlation with SPY.
- Lag-1 return autocorrelation.

Minimum observations and equivalent prior strengths are configured per feature
in `config/cold_start.yaml`. Own weights grow until the feature's rolling window
is full; they need not converge to one because a current 20-day statistic remains
sampling-noisy even when the asset has existed for years.

## Reproduce the audit

Selected representative assets:

```powershell
python -m core.router.cold_start_audit --symbols SPY QQQ TLT GLD
```

Entire active universe:

```powershell
python -m core.router.cold_start_audit --symbols ALL
```

Outputs:

- `reports/router/phase2_cold_start_audit.csv`
- `reports/router/phase2_summary.json`

## Verification evidence

Unit/integration suite: `21 passed`.

Full-universe audit at 2026-08-18:

```text
symbols:                           26
features:                          10
pseudo-IPO ages:                   7
posterior audit rows:              1,820
target-in-peer violations:         0
own-weight monotonicity violations: 0
non-finite posterior means:        0
status:                            PASS
```

Representative behavior:

- SPY uses broad-equity peers IWM/EFA/EEM; missing short-history features are
  supplied by their prior and own weight rises as observations become usable.
- TLT finds IEF/SHY government-bond peers and receives a low OOD score.
- GLD lacks the configured minimum of two same-class peers, falls back to global
  peers and receives a high OOD score. Phase 3 can learn or configure a
  conservative fallback using this signal.

## Leakage controls

- Target history is truncated before feature computation.
- Data before the pseudo-listing date cannot affect target-local features.
- Data after `as_of` is excluded.
- Benchmark history before listing is allowed, but target returns begin only
  within the visible target slice.
- Peer snapshots use the same `as_of`.
- Target symbol is excluded from peer candidates and prior moments.
- Metadata is selected by validity interval at `as_of`.

## Acceptance checklist

- [x] Unknown/short-history feature estimates carry uncertainty, not silent NaN
      imputation.
- [x] Shrinkage strength differs by feature.
- [x] Peer groups fall back hierarchically.
- [x] Unseen categories increase OOD score.
- [x] Target cannot leak into peer prior.
- [x] Pseudo-IPO ages recompute target features from truncated raw data.
- [x] Own weights are monotone as the visible window grows.
- [x] All 26 current assets complete the real-data audit.
- [x] Components remain independently testable.

## Known limitations deferred to Phase 3/research

- Current ETF metadata is maintained manually; individual-equity deployment
  needs a point-in-time fundamentals/security-master source.
- OOD scores and prior strengths are research defaults, not calibrated trading
  thresholds.
- Peer similarity is feature/metadata based; supervised metric learning from
  OOF expert-loss signatures belongs to Phase 3.
- The audit uses a fixed end date and multiple truncated ages. Phase 3 adds
  rolling time folds, asset holdouts, purge and embargo.
- No learned routing decision or forecast is produced in Phase 2.
