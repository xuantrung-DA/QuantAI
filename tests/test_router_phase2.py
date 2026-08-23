from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from core.preprocess import load_market_panel
from core.router.cold_features import ColdStartFeatureExtractor
from core.router.cold_start import ColdStartContextBuilder, PseudoIPOSimulator
from core.router.cold_start_config import load_cold_start_config
from core.router.cold_start_types import AssetProfile
from core.router.embedding import CrossSectionalEmbedder
from core.router.metadata import AssetMetadata, PointInTimeMetadataStore
from core.router.peers import HierarchicalPeerSelector


def synthetic_market(rows: int = 300) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=rows)
    records = []
    parameters = {
        "AAA": (0.0005, 0.008, 1_000_000),
        "BBB": (0.0004, 0.010, 900_000),
        "CCC": (0.0003, 0.012, 800_000),
        "DDD": (0.0002, 0.018, 500_000),
        "SPY": (0.0004, 0.009, 5_000_000),
    }
    for symbol, (drift, amplitude, volume) in parameters.items():
        index = np.arange(rows, dtype=float)
        log_return = drift + amplitude * np.sin(index / 7.0 + len(symbol))
        close = 100.0 * np.exp(np.cumsum(log_return))
        for date, price in zip(dates, close, strict=True):
            records.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": price * 0.999,
                    "high": price * 1.005,
                    "low": price * 0.995,
                    "close": price,
                    "adj_close": price,
                    "volume": volume,
                }
            )
    return pd.DataFrame(records)


def metadata_store() -> PointInTimeMetadataStore:
    base = dict(
        valid_from=pd.Timestamp("2023-01-02"),
        valid_to=None,
        industry="test",
        region="us",
        exchange="us",
        market_cap_tier="large",
        benchmark="SPY",
    )
    return PointInTimeMetadataStore(
        (
            AssetMetadata(symbol="AAA", asset_class="equity", sector="technology", **base),
            AssetMetadata(symbol="BBB", asset_class="equity", sector="technology", **base),
            AssetMetadata(symbol="CCC", asset_class="equity", sector="technology", **base),
            AssetMetadata(symbol="DDD", asset_class="equity", sector="energy", **base),
            AssetMetadata(symbol="SPY", asset_class="equity", sector="broad_market", **base),
        )
    )


def context_builder(market: pd.DataFrame | None = None) -> ColdStartContextBuilder:
    return ColdStartContextBuilder(
        raw_market=market if market is not None else synthetic_market(),
        metadata_store=metadata_store(),
        settings=load_cold_start_config(),
    )


@pytest.mark.real_data
def test_real_metadata_covers_every_downloaded_market_symbol() -> None:
    raw = load_market_panel("data/raw/market")
    store = PointInTimeMetadataStore.from_yaml("config/universe.yaml")
    assert set(store.symbols()) == set(raw["symbol"].unique())
    assert len(store.active(pd.Timestamp("2026-08-18"))) == 26


def test_short_history_extractor_is_causal_and_marks_unreliable_features() -> None:
    settings = load_cold_start_config()
    extractor = ColdStartFeatureExtractor(synthetic_market(), settings)
    as_of = pd.Timestamp("2024-02-23")
    estimate = extractor.extract("AAA", as_of, visible_days=5, benchmark="SPY")
    assert estimate.history_days == 5
    assert estimate.first_visible_date == pd.Timestamp("2024-02-19")
    assert estimate.get("liquidity_log_dollar_volume_20").value is not None
    assert estimate.get("volatility_20").value is None
    assert estimate.get("autocorrelation_1_60").value is None
    assert extractor.history("AAA", as_of, 5)["date"].max() == as_of


def test_pseudo_ipo_excludes_target_from_peers_and_uses_sector_hierarchy() -> None:
    as_of = synthetic_market()["date"].max()
    context = context_builder().build("AAA", as_of, visible_days=20)
    assert context.peer_selection.hierarchy_level == "sector"
    assert set(context.peer_selection.peer_symbols) == {"BBB", "CCC"}
    assert "AAA" not in context.peer_selection.peer_symbols
    assert abs(sum(context.peer_selection.weights) - 1.0) < 1e-8


def test_missing_own_feature_is_replaced_by_finite_peer_prior() -> None:
    as_of = synthetic_market()["date"].max()
    posterior = context_builder().build("AAA", as_of, visible_days=5).posterior
    index = posterior.feature_names.index("volatility_20")
    assert posterior.missing_mask[index]
    assert posterior.own_weights[index] == 0.0
    assert np.isfinite(posterior.means[index])
    assert np.isfinite(posterior.stds[index])


def test_feature_specific_own_weight_increases_with_visible_history() -> None:
    market = synthetic_market()
    as_of = market["date"].max()
    contexts = PseudoIPOSimulator(context_builder(market)).simulate(
        "AAA", as_of, ages=(5, 10, 20, 60)
    )
    feature = "volatility_20"
    weights = [
        context.posterior.own_weights[context.posterior.feature_names.index(feature)]
        for context in contexts
    ]
    assert weights == sorted(weights)
    assert weights[0] == 0.0
    assert weights[-1] > 0.6


def test_target_data_outside_visible_window_cannot_change_context() -> None:
    market = synthetic_market()
    as_of = market["date"].max()
    original = context_builder(market).build("AAA", as_of, visible_days=20)
    visible_start = original.local_estimate.first_visible_date

    changed = market.copy()
    old_target = changed["symbol"].eq("AAA") & changed["date"].lt(visible_start)
    changed.loc[old_target, ["open", "high", "low", "close", "adj_close"]] *= 50.0
    future_date = as_of + pd.offsets.BDay(1)
    future = changed.loc[changed["symbol"].eq("AAA")].tail(1).copy()
    future["date"] = future_date
    future[["open", "high", "low", "close", "adj_close"]] *= 100.0
    changed = pd.concat([changed, future], ignore_index=True)

    altered = context_builder(changed).build("AAA", as_of, visible_days=20)
    np.testing.assert_allclose(original.posterior.means, altered.posterior.means)
    assert original.peer_selection.peer_symbols == altered.peer_selection.peer_symbols


def test_embedding_marks_unseen_categories_and_hierarchy_falls_back() -> None:
    builder = context_builder()
    as_of = synthetic_market()["date"].max()
    target_metadata = replace(
        metadata_store().get("AAA", as_of),
        symbol="NEW",
        asset_class="unknown_asset_class",
        sector="unknown_sector",
    )
    target_estimate = builder.extractor.extract("AAA", as_of, 20, "SPY")
    target_estimate = replace(target_estimate, symbol="NEW")
    target = AssetProfile(target_metadata, target_estimate)
    candidates = tuple(
        AssetProfile(
            metadata_store().get(symbol, as_of),
            builder.extractor.extract(symbol, as_of, 252, "SPY"),
        )
        for symbol in ("BBB", "CCC", "DDD", "SPY")
    )
    embedder = CrossSectionalEmbedder(
        builder.settings.peer.categorical_fields,
        builder.settings.peer.numeric_features,
    ).fit(candidates)
    assert embedder.transform(target).unknown_category_count >= 2
    selection = HierarchicalPeerSelector(builder.settings.peer).select(target, candidates)
    assert selection.hierarchy_level == "global"
    assert selection.ood_score >= builder.settings.peer.penalty("global")


def test_pseudo_ipo_simulator_uses_exact_feasible_ages() -> None:
    market = synthetic_market()
    as_of = market["date"].max()
    contexts = PseudoIPOSimulator(context_builder(market)).simulate(
        "AAA", as_of, ages=(5, 20, 60, 400)
    )
    assert tuple(context.posterior.history_days for context in contexts) == (5, 20, 60)
    assert len({context.local_estimate.first_visible_date for context in contexts}) == 3
