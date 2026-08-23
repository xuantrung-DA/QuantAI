# QuantAI V2 Data Contract

Status: **DRAFT FOR PHASE-1 SOURCE VERIFICATION**  
Contract ID: `quantai_v2_cross_sectional_alpha_001`

## Universe and period

- Historical S&P 500 membership by effective date.
- Permanent asset identity: `permaticker`; ticker is display metadata only.
- Raw warm-up begins in 1998 where available.
- Research decisions: 2004-01-01 through 2023-12-29.
- Sealed decisions: 2024-01-01 through 2025-12-31.
- The source may extend through 2026-03-31 only to construct h60 exits for the last sealed
  decisions. Those rows are part of the sealed boundary, not research data.
- Point-in-time eligibility requires price ≥ USD 5, trailing 20-session median dollar
  volume ≥ USD 10 million and 60 observed price sessions.

The project may claim survivorship-safe membership only after automated reconciliation of
historical additions/deletions, delisted securities and corporate actions passes.

## Sources

| Role | Source | Contract |
|---|---|---|
| Prices, fundamentals, membership, actions, events | Sharadar | Authenticated; personal research; no redistribution |
| Filing timestamps/XBRL verification | SEC EDGAR | Public API; comply with SEC access policy |
| Volatility context | Cboe VIX history | Website terms apply |

Sharadar authentication uses local environment variable `SHARADAR_API_KEY`. SEC requests
must provide a local `SEC_USER_AGENT` identifying the application and contact email. Neither
value is stored in committed configs, manifests or logs.

Consensus analyst estimates and earnings surprise are not part of V2-core because a
verified point-in-time source has not been contracted. Their absence must be represented as
an unsupported feature family, never silently imputed.

## Information timing

Decision occurs after market close on session `t`; entry is total-return-adjusted open on
`t+1`; exit is total-return-adjusted close on `t+h`.

Every fundamental observation retains:

```text
asset_id
fiscal_period_end
report_period
filing_date
accepted_timestamp (when available)
available_from
source_revision
dimension
```

If only a date is available, `available_from` is the next trading session. Backtests may use
only `ARQ`, `ARY`, or `ART`. A backward as-of join is mandatory and must prove:

```text
available_from <= decision_timestamp
```

## Prices and corporate actions

- Use split-adjusted OHLCV plus a coherent total-return adjustment factor.
- Do not mix unadjusted open with dividend-adjusted close.
- Reconcile splits, dividends, spinoffs, ticker changes, listing/delisting and mergers.
- Delisting returns are included where the source supports them; missing terminal values are
  a data-quality failure, not zero return.

## Canonical panel key

```text
timestamp, asset_id
```

The panel also contains membership/tradability flags, historical sector, source availability,
feature age, missingness, data-quality flags and h20/h60 targets.

## Storage and publication

Raw, interim, processed and sealed products are immutable, checksum-addressed and ignored by
Git. API keys live only in environment variables. No licensed ticker-level history may be
published. Reports may expose aggregated, non-reconstructable research metrics.

Every network entrypoint is additionally denied by default through
`config/v2/data_download_authorization.yaml`. Approval must name the stage, provider, table,
maximum request count and maximum response bytes; a general network flag is insufficient.
Downloaded tables must pass the provider schema gate before downstream use.

## Freeze conditions

This contract cannot be frozen until sample downloads validate schemas, dates, identifier
continuity, historical sector availability, delisting handling and license constraints.
