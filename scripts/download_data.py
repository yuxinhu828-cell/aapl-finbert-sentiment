"""Acquire the final AAPL news and adjusted-price inputs.

The script intentionally writes third-party raw files to data/raw, which is ignored by the
project. It is kept separate from the analysis so that acquisition can be audited and repeated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

DATASET_ID = "Zihan1004/FNSPID"
DATASET_REVISION = "bf9189c41527198897d1af3e17b1a0095279fc45"
MODEL_SOURCE_NOTE = (
    "FNSPID official Hugging Face release; the exact dataset revision is recorded by the "
    "datasets library when the acquisition runs."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_value(row: dict, names: tuple[str, ...]) -> str:
    lowered = {str(key).lower().replace(" ", "_"): value for key, value in row.items()}
    for name in names:
        if name in lowered and lowered[name] is not None:
            return str(lowered[name])
    return ""


def parse_source_date(value: str):
    """Parse FNSPID dates such as ``2020-06-05 06:30:54 UTC`` and ISO timestamps."""

    text = str(value).strip()
    if not text:
        return None
    normalized = text.replace(" UTC", "+00:00").replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def acquire_news(output_path: Path, start_year: int, end_year: int) -> dict:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The news acquisition stage requires the 'datasets' package. Install the project "
            "requirements before running this script."
        ) from error

    import csv
    from datetime import date

    rows_written = 0
    rows_seen = 0
    rows_not_aapl = 0
    rows_missing_date = 0
    rows_invalid_date = 0
    rows_outside_range = 0
    rows_missing_text = 0
    start_date = date(start_year, 1, 1)
    end_date = date(end_year, 12, 31)
    dataset = load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        split="train",
        streaming=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=["published_at", "headline", "url", "ticker"],
        )
        writer.writeheader()
        for row in dataset:
            rows_seen += 1
            ticker = choose_value(row, ("stock_symbol", "stock", "ticker", "symbol"))
            if ticker and ticker.upper() != "AAPL":
                rows_not_aapl += 1
                continue
            published_at = choose_value(
                row,
                ("published_at", "date", "datetime", "timestamp", "time"),
            )
            if not published_at:
                rows_missing_date += 1
                continue
            parsed = parse_source_date(published_at)
            if parsed is None:
                rows_invalid_date += 1
                continue
            if not (start_date <= parsed.date() <= end_date):
                rows_outside_range += 1
                continue
            headline = choose_value(
                row,
                ("headline", "article_title", "title", "article", "text"),
            )
            url = choose_value(row, ("url", "article_url", "link"))
            if not headline or not url:
                rows_missing_text += 1
                continue
            writer.writerow({
                "published_at": published_at,
                "headline": headline,
                "url": url,
                "ticker": "AAPL",
            })
            rows_written += 1

    return {
        "source": DATASET_ID,
        "revision": DATASET_REVISION,
        "source_note": MODEL_SOURCE_NOTE,
        "streaming_rows_seen": rows_seen,
        "aapl_rows_written": rows_written,
        "rows_skipped_not_aapl": rows_not_aapl,
        "rows_skipped_missing_date": rows_missing_date,
        "rows_skipped_invalid_date": rows_invalid_date,
        "rows_skipped_outside_date_range": rows_outside_range,
        "rows_skipped_missing_headline_or_url": rows_missing_text,
    }


def acquire_prices(output_path: Path, start: str, end: str) -> dict:
    try:
        import yfinance as yf
    except ImportError as error:
        raise RuntimeError(
            "The price acquisition stage requires the 'yfinance' package. Install the project "
            "requirements before running this script."
        ) from error

    frame = yf.download(
        "AAPL",
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        actions=False,
    )
    if frame.empty:
        raise RuntimeError("Yahoo Finance returned no AAPL price rows.")
    if hasattr(frame.columns, "levels") and len(frame.columns.levels) > 1:
        frame.columns = [column[0] for column in frame.columns]
    frame = frame.reset_index()
    date_column = "Date" if "Date" in frame.columns else "date"
    adjusted_column = "Adj Close" if "Adj Close" in frame.columns else "adj_close"
    if adjusted_column not in frame.columns:
        raise RuntimeError("The downloaded price file does not contain adjusted close values.")
    output = frame[[date_column, adjusted_column]].rename(
        columns={date_column: "session_date", adjusted_column: "adjusted_close"}
    )
    output["session_date"] = output["session_date"].astype(str).str[:10]
    output.to_csv(output_path, index=False)
    return {
        "source": "Yahoo Finance via yfinance",
        "ticker": "AAPL",
        "start": start,
        "end_exclusive": end,
        "rows_written": len(output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--start", default="2019-12-01")
    parser.add_argument("--end", default="2024-01-15")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2023)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    news_path = args.output_dir / "news_aapl.csv"
    prices_path = args.output_dir / "aapl_prices.csv"
    try:
        news_manifest = acquire_news(news_path, args.start_year, args.end_year)
        price_manifest = acquire_prices(prices_path, args.start, args.end)
    except Exception as error:  # noqa: BLE001 - command-line boundary needs a useful message.
        print(f"Acquisition failed: {error}", file=sys.stderr)
        return 1

    manifest = {
        "retrieved_at": datetime.now(UTC).isoformat(),
        "news": news_manifest,
        "prices": price_manifest,
        "news_file_sha256": sha256_file(news_path),
        "prices_file_sha256": sha256_file(prices_path),
    }
    (args.output_dir / "acquisition_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
