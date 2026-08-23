"""Download and validate the reproducible Phase-1 daily dataset.

Sources
-------
* Yahoo Finance chart endpoint: adjusted daily OHLCV and corporate actions.
* Federal Reserve Bank of St. Louis (FRED): daily/weekly market and macro series.

Only Python's standard library is required. Raw values are not imputed or aligned;
that belongs in the feature pipeline where release timing can be handled explicitly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MARKET_DIR = ROOT / "raw" / "market"
EVENTS_DIR = ROOT / "raw" / "corporate_actions"
MACRO_DIR = ROOT / "raw" / "macro"

ASSETS = {
    # Broad equity and regional beta
    "SPY": "US large-cap equity",
    "QQQ": "US Nasdaq-100 equity",
    "IWM": "US small-cap equity",
    "EFA": "Developed ex-US equity",
    "EEM": "Emerging-market equity",
    # Rates and credit
    "TLT": "Long-duration US Treasuries",
    "IEF": "Intermediate US Treasuries",
    "SHY": "Short-duration US Treasuries",
    "LQD": "Investment-grade corporate bonds",
    "HYG": "High-yield corporate bonds",
    # Real assets, USD and cash proxy
    "GLD": "Gold",
    "DBC": "Broad commodities",
    "VNQ": "US real estate",
    "UUP": "US dollar",
    "BIL": "US Treasury bills / cash proxy",
    # US sector panel
    "XLB": "US materials sector",
    "XLC": "US communication-services sector",
    "XLE": "US energy sector",
    "XLF": "US financial sector",
    "XLI": "US industrial sector",
    "XLK": "US technology sector",
    "XLP": "US consumer-staples sector",
    "XLRE": "US real-estate sector",
    "XLU": "US utilities sector",
    "XLV": "US health-care sector",
    "XLY": "US consumer-discretionary sector",
}

FRED_SERIES = {
    "VIXCLS": "CBOE VIX close",
    "DFF": "Effective federal funds rate",
    "DGS2": "2-year US Treasury yield",
    "DGS10": "10-year US Treasury yield",
    "T10Y2Y": "10-year minus 2-year Treasury spread",
    # ICE's high-yield OAS on FRED is limited to three years from April 2026.
    # BAA10Y preserves a much longer daily credit-risk history for Phase 1.
    "BAA10Y": "Moody's Baa corporate yield minus 10-year Treasury spread",
    "DTWEXBGS": "Trade-weighted US dollar index: broad",
}

PRICE_COLUMNS = ["date", "open", "high", "low", "close", "adj_close", "volume"]
EVENT_COLUMNS = ["date", "event", "value", "numerator", "denominator"]
USER_AGENT = "QuantAI-research-data/1.0"


def fetch(url: str, retries: int = 4) -> bytes:
    """Fetch bytes with bounded exponential backoff."""
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=60) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Download failed after {retries} attempts: {url}") from last_error


def iso_date(epoch_seconds: int) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).date().isoformat()


def clean_number(value: Any) -> int | float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def download_market(symbol: str, start: date, end: date) -> tuple[Path, Path, str]:
    # Yahoo's period2 is exclusive.
    period1 = int(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc).timestamp())
    exclusive_end = end + timedelta(days=1)
    period2 = int(
        datetime.combine(exclusive_end, datetime.min.time(), tzinfo=timezone.utc).timestamp()
    )
    params = urlencode(
        {
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}?{params}"
    payload = json.loads(fetch(url))
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"Yahoo error for {symbol}: {chart['error']}")
    result = chart.get("result")
    if not result:
        raise RuntimeError(f"Yahoo returned no data for {symbol}")

    block = result[0]
    timestamps = block.get("timestamp", [])
    quote_block = block.get("indicators", {}).get("quote", [{}])[0]
    adj_block = block.get("indicators", {}).get("adjclose", [{}])[0]
    adj_close = adj_block.get("adjclose", [None] * len(timestamps))
    rows: list[dict[str, Any]] = []
    for index, timestamp in enumerate(timestamps):
        row = {
            "date": iso_date(timestamp),
            "open": clean_number(quote_block.get("open", [None] * len(timestamps))[index]),
            "high": clean_number(quote_block.get("high", [None] * len(timestamps))[index]),
            "low": clean_number(quote_block.get("low", [None] * len(timestamps))[index]),
            "close": clean_number(quote_block.get("close", [None] * len(timestamps))[index]),
            "adj_close": clean_number(adj_close[index]),
            "volume": clean_number(quote_block.get("volume", [None] * len(timestamps))[index]),
        }
        # Do not fabricate incomplete bars; retain only real daily observations.
        if row["close"] is not None:
            rows.append(row)

    rows.sort(key=lambda row: row["date"])
    price_path = MARKET_DIR / f"{symbol}.csv"
    write_csv(price_path, PRICE_COLUMNS, rows)

    event_rows: list[dict[str, Any]] = []
    events = block.get("events", {})
    for event in events.get("dividends", {}).values():
        event_rows.append(
            {
                "date": iso_date(event["date"]),
                "event": "dividend",
                "value": clean_number(event.get("amount")),
                "numerator": "",
                "denominator": "",
            }
        )
    for event in events.get("splits", {}).values():
        numerator = clean_number(event.get("numerator"))
        denominator = clean_number(event.get("denominator"))
        split_value = (
            numerator / denominator
            if numerator is not None and denominator not in (None, 0)
            else None
        )
        event_rows.append(
            {
                "date": iso_date(event["date"]),
                "event": "split",
                "value": clean_number(split_value),
                "numerator": numerator,
                "denominator": denominator,
            }
        )
    event_rows.sort(key=lambda row: (row["date"], row["event"]))
    events_path = EVENTS_DIR / f"{symbol}.csv"
    write_csv(events_path, EVENT_COLUMNS, event_rows)
    return price_path, events_path, url


def download_fred(series_id: str) -> tuple[Path, str]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={quote(series_id)}"
    raw = fetch(url).decode("utf-8-sig")
    reader = csv.reader(raw.splitlines())
    rows = list(reader)
    if not rows or len(rows[0]) != 2:
        raise RuntimeError(f"Unexpected FRED schema for {series_id}")
    normalized = [{"date": row[0], "value": row[1]} for row in rows[1:] if len(row) == 2]
    path = MACRO_DIR / f"{series_id}.csv"
    write_csv(path, ["date", "value"], normalized)
    return path, url


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_csv(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    dates = [row["date"] for row in rows]
    if path.parent == EVENTS_DIR:
        unique_keys = {(row["date"], row["event"]) for row in rows}
        duplicate_dates = len(rows) - len(unique_keys)
    else:
        duplicate_dates = len(dates) - len(set(dates))
    if dates != sorted(dates):
        raise ValueError(f"Dates are not sorted in {path}")
    if duplicate_dates:
        raise ValueError(f"Duplicate observation keys found in {path}")

    report: dict[str, Any] = {
        "rows": len(rows),
        "start": dates[0] if dates else None,
        "end": dates[-1] if dates else None,
        "duplicate_dates": duplicate_dates,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }
    if path.parent == MARKET_DIR:
        missing = {column: 0 for column in PRICE_COLUMNS[1:]}
        invalid_ohlc = 0
        for row in rows:
            for column in missing:
                if row[column] == "":
                    missing[column] += 1
            if all(row[column] != "" for column in ("open", "high", "low", "close")):
                opening, high, low, close = map(
                    float, (row["open"], row["high"], row["low"], row["close"])
                )
                if high < max(opening, low, close) or low > min(opening, high, close):
                    invalid_ohlc += 1
        if invalid_ohlc:
            raise ValueError(f"Invalid OHLC relationships found in {path}")
        report["missing"] = missing
        report["invalid_ohlc_rows"] = invalid_ohlc
    elif path.parent == MACRO_DIR:
        report["missing_values"] = sum(row["value"] in ("", ".") for row in rows)
    return report


def write_catalog(entries: list[dict[str, Any]]) -> None:
    columns = ["dataset", "id", "description", "frequency", "path", "source"]
    write_csv(ROOT / "catalog.csv", columns, entries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(1990, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.end < args.start:
        raise ValueError("--end must not be earlier than --start")

    for directory in (MARKET_DIR, EVENTS_DIR, MACRO_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_market_start": args.start.isoformat(),
        "requested_market_end": args.end.isoformat(),
        "files": [],
    }
    catalog: list[dict[str, Any]] = []

    for symbol, description in ASSETS.items():
        print(f"[market] {symbol}", flush=True)
        price_path, events_path, source_url = download_market(symbol, args.start, args.end)
        for kind, path in (("market", price_path), ("corporate_actions", events_path)):
            details = inspect_csv(path)
            manifest["files"].append(
                {
                    "dataset": kind,
                    "id": symbol,
                    "path": path.relative_to(ROOT).as_posix(),
                    "description": description,
                    "source_url": source_url,
                    **details,
                }
            )
        catalog.append(
            {
                "dataset": "market",
                "id": symbol,
                "description": description,
                "frequency": "daily",
                "path": price_path.relative_to(ROOT).as_posix(),
                "source": "Yahoo Finance",
            }
        )

    for series_id, description in FRED_SERIES.items():
        print(f"[macro] {series_id}", flush=True)
        path, source_url = download_fred(series_id)
        details = inspect_csv(path)
        manifest["files"].append(
            {
                "dataset": "macro",
                "id": series_id,
                "path": path.relative_to(ROOT).as_posix(),
                "description": description,
                "source_url": source_url,
                **details,
            }
        )
        catalog.append(
            {
                "dataset": "macro",
                "id": series_id,
                "description": description,
                "frequency": "native (daily or weekly)",
                "path": path.relative_to(ROOT).as_posix(),
                "source": "FRED",
            }
        )

    write_catalog(catalog)
    manifest_path = ROOT / "phase1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest['files'])} files and {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
