# QuantAI data

Phase 1 is a compact daily dataset for building honest XGBoost/LightGBM
baselines before adding expensive or high-dimensional data.

## Contents

- `raw/market/`: 26 liquid US-listed ETFs with daily OHLCV and adjusted close.
- `raw/corporate_actions/`: dividends and splits returned with each ETF.
- `raw/macro/`: VIX, policy rate, Treasury yields/curve, credit spread and USD.
- `catalog.csv`: human-readable data catalog.
- `phase1_manifest.json`: row counts, coverage, missing counts and SHA-256 hashes.
- `scripts/download_phase1.py`: standard-library-only reproducible downloader.

The asset universe covers broad/regional equities, US equity sectors, rates,
credit, gold, commodities, real estate, the US dollar and a cash proxy. It is
suited to direction/ranking/regime baselines and multi-asset allocation.

## Reproduce

From the repository root:

```powershell
python data/scripts/download_phase1.py --start 1990-01-01
```

Each ETF naturally begins at its inception date. Existing raw files are replaced
only after the corresponding response has been downloaded and parsed.

## Modeling rules

1. Keep `raw/` immutable. Write aligned data, features and labels elsewhere.
2. Use `adj_close` for total-return-like price features; use unadjusted OHLC for
   intraday range features. Never mix them silently.
3. Lag every feature by the information-availability time. A value dated `t` is
   not automatically tradable at the open of `t`.
4. FRED CSVs contain the latest revised history, not point-in-time vintages.
   Daily market-observable series are acceptable for the first baseline; use
   ALFRED vintages before adding revisable macro releases such as CPI or GDP.
5. Split chronologically. Prefer walk-forward evaluation with an embargo; never
   random-shuffle time-series samples.
6. Fit imputers, scalers and feature selectors on the training window only.
7. Model transaction costs and use the next executable price when constructing
   labels and backtests.

## Deferred to later phases

Constituent-level equities/delisted securities, fundamentals, analyst estimates,
news/sentiment, options surfaces, intraday bars, order book, crypto, alternative
data and point-in-time macro vintages are deliberately excluded for now.

Data is for research, subject to each provider's terms. Source URLs are preserved
in the manifest; do not redistribute provider data without checking its license.

## Processed model panel

Build the shared panel and EDA report from the repository root:

```powershell
python -m core.preprocess --config config/pipeline.yaml --with-eda
```

This produces `processed/model_panel.parquet` and
`processed/feature_manifest.json`. The model panel intentionally retains missing
feature values; fit any imputer/scaler inside each training fold only.
