"""Run a reproducible Phase-2 pseudo-IPO audit on real market data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import resolve_path
from core.preprocess import load_market_panel
from core.router.cold_start import ColdStartContextBuilder, PseudoIPOSimulator
from core.router.cold_start_config import load_cold_start_config
from core.router.metadata import PointInTimeMetadataStore


def run(
    symbols: tuple[str, ...],
    as_of: pd.Timestamp | None = None,
    output_directory: str | Path = "reports/router",
) -> tuple[Path, Path]:
    raw = load_market_panel("data/raw/market")
    as_of = as_of or pd.Timestamp(raw["date"].max())
    settings = load_cold_start_config()
    metadata = PointInTimeMetadataStore.from_yaml()
    builder = ColdStartContextBuilder(raw, metadata, settings)
    simulator = PseudoIPOSimulator(builder)
    selected_symbols = (
        tuple(record.symbol for record in metadata.active(as_of))
        if symbols == ("ALL",)
        else tuple(symbol.upper() for symbol in symbols)
    )

    rows: list[dict[str, object]] = []
    for symbol in selected_symbols:
        contexts = simulator.simulate(symbol, as_of)
        for context in contexts:
            posterior = context.posterior
            for index, feature in enumerate(posterior.feature_names):
                rows.append(
                    {
                        "symbol": symbol,
                        "as_of": as_of.date().isoformat(),
                        "pseudo_age": posterior.history_days,
                        "first_visible_date": (
                            context.local_estimate.first_visible_date.date().isoformat()
                        ),
                        "peer_level": posterior.peer_group_id,
                        "peer_symbols": "|".join(posterior.peer_symbols),
                        "ood_score": posterior.ood_score,
                        "feature": feature,
                        "posterior_mean": posterior.means[index],
                        "posterior_std": posterior.stds[index],
                        "effective_n": posterior.effective_n[index],
                        "own_weight": posterior.own_weights[index],
                        "own_feature_missing": posterior.missing_mask[index],
                    }
                )

    audit = pd.DataFrame(rows).sort_values(["symbol", "feature", "pseudo_age"])
    output = resolve_path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "phase2_cold_start_audit.csv"
    json_path = output / "phase2_summary.json"
    audit.to_csv(csv_path, index=False)

    peer_violations = int(
        audit.apply(
            lambda row: row["symbol"] in str(row["peer_symbols"]).split("|"), axis=1
        ).sum()
    )
    monotonic_violations = 0
    for _, group in audit.groupby(["symbol", "feature"]):
        weights = group.sort_values("pseudo_age")["own_weight"].to_numpy(dtype=float)
        monotonic_violations += int(np.any(np.diff(weights) < -1e-12))
    nonfinite_means = int((~np.isfinite(audit["posterior_mean"].to_numpy(dtype=float))).sum())
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of": as_of.isoformat(),
        "symbols": list(selected_symbols),
        "rows": len(audit),
        "features": len(settings.features),
        "pseudo_ipo_ages": list(settings.pseudo_ipo_ages),
        "target_in_peer_violations": peer_violations,
        "own_weight_monotonicity_violations": monotonic_violations,
        "nonfinite_posterior_means": nonfinite_means,
        "minimum_ood_score": float(audit["ood_score"].min()),
        "maximum_ood_score": float(audit["ood_score"].max()),
        "status": (
            "PASS"
            if peer_violations == 0 and monotonic_violations == 0 and nonfinite_means == 0
            else "FAIL"
        ),
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["SPY", "QQQ", "TLT", "GLD"],
        help="Symbols to audit, or ALL for every active symbol",
    )
    parser.add_argument("--as-of", type=pd.Timestamp, default=None)
    parser.add_argument("--output", default="reports/router")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    csv_path, json_path = run(tuple(args.symbols), args.as_of, args.output)
    print(f"Audit: {csv_path}")
    print(f"Summary: {json_path}")
    with json_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
