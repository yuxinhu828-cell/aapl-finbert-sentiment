"""Validate AAPL news and assign every usable headline to an uploaded price session."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

START_DATE = pd.Timestamp("2020-01-01")
END_DATE = pd.Timestamp("2023-12-31")


def normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_column(frame: pd.DataFrame, aliases: tuple[str, ...], required: bool = True) -> str | None:
    names = {normalized_name(column): column for column in frame.columns}
    for alias in aliases:
        if normalized_name(alias) in names:
            return names[normalized_name(alias)]
    if required:
        raise ValueError(f"Could not find any of these columns: {', '.join(aliases)}")
    return None


def build_session_lookup() -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return an independent XNYS lookup for compatibility with older callers."""

    try:
        import exchange_calendars as xcals
    except ImportError as error:
        raise RuntimeError(
            "The alignment stage requires exchange-calendars. Install requirements.txt first."
        ) from error

    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range("2019-12-01", "2024-01-15")
    schedule = calendar.schedule.loc[sessions[0] : sessions[-1]]
    closes = pd.DatetimeIndex(schedule["close"].dt.tz_convert("UTC"))
    return pd.DatetimeIndex(sessions.tz_localize(None)), closes


def build_uploaded_session_lookup(path: Path) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Use the uploaded price dates so cleaning and the audit use one session index."""

    raw = pd.read_csv(path)
    date_column = find_column(raw, ("session_date", "date", "datetime"))
    parsed_dates = pd.to_datetime(raw[date_column], errors="coerce").dt.normalize()
    session_dates = pd.DatetimeIndex(parsed_dates.dropna().drop_duplicates().sort_values())
    if not len(session_dates):
        raise ValueError("The price file does not contain any valid session dates.")
    import exchange_calendars as xcals

    schedule = xcals.get_calendar("XNYS").schedule
    unknown = session_dates.difference(schedule.index.tz_localize(None))
    if len(unknown):
        raise ValueError(f"Price dates outside the NYSE calendar: {list(unknown[:5])}")
    closes = pd.DatetimeIndex(schedule.loc[session_dates, "close"])
    return session_dates, closes


def is_date_only(value: str) -> bool:
    return bool(re.fullmatch(r"\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}\s*", value))


def parse_publication_timestamp(value: str) -> pd.Timestamp | None:
    """Parse source values as UTC, accepting strings such as ``... UTC`` and ``...Z``."""

    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed


def assign_session(
    value: str, session_dates: pd.DatetimeIndex, closes: pd.DatetimeIndex
) -> str | None:
    """Assign a headline without allowing publication after the session cutoff into its features.

    Plain dates and timestamps exactly at midnight UTC are treated as date-only values. This is
    intentional: the uploaded extract uses midnight UTC for records whose publication time is not
    reliable. Such records move strictly after their source calendar date. Other timestamps use the
    first uploaded session close at or after publication; after-close, weekend, and holiday records
    therefore move to the next eligible session.
    """

    text = str(value).strip()
    if not text:
        return None
    parsed = parse_publication_timestamp(text)
    if parsed is None:
        return None
    is_midnight_utc = parsed.time() == datetime.min.time()
    if is_date_only(text) or is_midnight_utc:
        source_date = parsed.tz_convert("UTC").tz_localize(None).normalize()
        position = session_dates.searchsorted(source_date, side="right")
    else:
        position = closes.searchsorted(parsed, side="left")
    if position >= len(session_dates):
        return None
    session_date = session_dates[position]
    if session_date < START_DATE or session_date > END_DATE:
        return None
    return session_date.strftime("%Y-%m-%d")


def make_id(headline: str, url: str, published_at: str, session_date: str) -> str:
    value = f"{headline}\x1f{url}\x1f{published_at}\x1f{session_date}".encode()
    return hashlib.sha256(value).hexdigest()[:24]


def load_price_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len(pd.read_csv(path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", type=Path, required=True)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.news, dtype=str, keep_default_na=False)
    date_column = find_column(
        raw,
        (
            "published_at",
            "publication_timestamp_utc",
            "publication_date_utc",
            "publication_date",
            "date",
            "datetime",
            "timestamp",
            "time",
        ),
    )
    headline_column = find_column(raw, ("headline", "article_title", "title", "article", "text"))
    url_column = find_column(raw, ("url", "article_url", "link"))
    frame = pd.DataFrame(
        {
            "published_at_raw": raw[date_column].astype(str).str.strip(),
            "headline": raw[headline_column].astype(str).str.strip(),
            "url": raw[url_column].astype(str).str.strip(),
        }
    )
    input_count = len(frame)
    valid_text = frame["published_at_raw"].ne("") & frame["headline"].ne("") & frame["url"].ne("")
    invalid_count = int((~valid_text).sum())
    frame = frame.loc[valid_text].copy()
    frame["headline"] = frame["headline"].str.split().str.join(" ")
    frame = frame.sort_values(["published_at_raw", "url", "headline"], kind="mergesort")

    before_url_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["url"], keep="first")
    after_url_dedup = len(frame)
    frame["headline_key"] = frame["headline"].str.casefold()
    before_headline_dedup = len(frame)
    frame = frame.drop_duplicates(subset=["headline_key"], keep="first")
    after_headline_dedup = len(frame)

    session_dates, closes = build_uploaded_session_lookup(args.prices)
    frame["session_date"] = [
        assign_session(value, session_dates, closes) for value in frame["published_at_raw"]
    ]
    unresolved_count = int(frame["session_date"].isna().sum())
    frame = frame.dropna(subset=["session_date"]).copy()
    frame["published_at"] = frame["published_at_raw"]
    frame["news_id"] = [
        make_id(headline, url, published_at, session_date)
        for headline, url, published_at, session_date in frame[
            ["headline", "url", "published_at", "session_date"]
        ].itertuples(index=False, name=None)
    ]
    cleaned = frame[["news_id", "headline", "url", "published_at", "session_date"]].reset_index(
        drop=True
    )
    cleaned.to_csv(args.output_dir / "cleaned_news.csv", index=False)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_file": str(args.news),
        "price_file": str(args.prices),
        "price_input_rows": load_price_count(args.prices),
        "date_range": {"start": "2020-01-01", "end": "2023-12-31"},
        "input_news_rows": input_count,
        "invalid_record_rows_removed": invalid_count,
        "unresolved_or_out_of_range_dates_removed": unresolved_count,
        "rows_before_url_deduplication": before_url_dedup,
        "rows_after_url_deduplication": after_url_dedup,
        "rows_before_headline_deduplication": before_headline_dedup,
        "rows_after_headline_deduplication": after_headline_dedup,
        "rows_written": len(cleaned),
        "alignment_rule": {
            "timestamp_timezone": "UTC when timezone is absent or supplied as UTC",
            "session_source": "uploaded continuous AAPL price-session dates",
            "timestamped_news": "earliest uploaded session close at or after publication",
            "weekend_holiday_after_close": "next eligible uploaded session",
            "midnight_utc_news": "treated as date-only because timestamp precision is unreliable",
            "date_only_news": "first eligible uploaded session strictly after the source date",
        },
    }
    (args.output_dir / "cleaning_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
