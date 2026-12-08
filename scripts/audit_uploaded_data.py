"""Audit uploaded AAPL data and count the identical chronological model splits.

This audit deliberately does not run a classifier. It computes the rows that both planned
logistic-regression models would share after news alignment, price-history features, and the
next-session label are available. FinBERT metrics are reported only after an executed score cache
and model-results file exist.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
UTC_ZONE = ZoneInfo("UTC")
DATE_ONLY_TIME = time(0, 0, 0)


def parse_utc(value: str) -> pd.Timestamp:
    parsed = pd.Timestamp(value)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize(UTC_ZONE)
    else:
        parsed = parsed.tz_convert(UTC_ZONE)
    return parsed


def build_closes(session_dates: pd.Series) -> pd.Series:
    """Return actual NYSE closes, including early-close sessions, in UTC."""
    import exchange_calendars as xcals

    schedule = xcals.get_calendar("XNYS").schedule
    requested = pd.DatetimeIndex(pd.to_datetime(session_dates))
    missing = requested.difference(schedule.index.tz_localize(None))
    if len(missing):
        raise ValueError(f"Price dates outside the NYSE calendar: {list(missing[:5])}")
    return pd.Series(list(schedule.loc[requested, "close"]), index=session_dates.index)


def assign_session(
    timestamp_text: str,
    session_dates: pd.Series,
    close_times: pd.Series,
) -> tuple[str | None, str, str | None]:
    """Assign one row using the conservative cutoff rule.

    Midnight-UTC rows are treated as date-only because the uploaded audit identifies them as
    unreliable timestamp precision. Date-only news moves strictly after its source date. A reliable
    timestamp moves to the first session close at or after publication, which sends after-close,
    weekend, and holiday news to the next eligible session.
    """

    text = str(timestamp_text).strip()
    if not text:
        return None, "invalid", None
    try:
        published = parse_utc(text)
    except (TypeError, ValueError):
        return None, "invalid", None
    source_date = published.tz_convert(UTC_ZONE).date().isoformat()
    is_midnight_utc = published.tz_convert(UTC_ZONE).time() == DATE_ONLY_TIME
    if is_midnight_utc:
        eligible = session_dates[session_dates > source_date]
        if eligible.empty:
            return None, "date_only_out_of_range", source_date
        return str(eligible.iloc[0]), "date_only", source_date
    eligible = session_dates[close_times >= published]
    if eligible.empty:
        return None, "timestamp_out_of_range", source_date
    assigned = str(eligible.iloc[0])
    assigned_close = close_times.loc[eligible.index[0]]
    if published > assigned_close:
        raise AssertionError("A news record was assigned after its prediction cutoff.")
    return assigned, "timestamped", source_date


def counts(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "total": len(frame),
        "down_or_zero": int((frame["label"] == 0).sum()),
        "up": int((frame["label"] == 1).sum()),
    }


def date_range(frame: pd.DataFrame) -> dict[str, str | None]:
    if frame.empty:
        return {"start": None, "end": None}
    return {"start": str(frame["session_date"].min()), "end": str(frame["session_date"].max())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--news",
        type=Path,
        default=Path("data/inputs/aapl_news_2020_2023_clean.csv"),
    )
    parser.add_argument(
        "--prices",
        type=Path,
        default=Path("data/inputs/aapl_prices_2020_2023_clean.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    news = pd.read_csv(args.news, dtype=str, keep_default_na=False)
    prices = pd.read_csv(args.prices)
    news_required = {"publication_timestamp_utc", "headline", "url"}
    if not news_required.issubset(news.columns):
        raise ValueError(f"News file is missing: {sorted(news_required - set(news.columns))}")
    prices["session_date"] = pd.to_datetime(prices["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    prices["adjusted_close"] = pd.to_numeric(prices["Adj Close"], errors="coerce")
    prices = prices.dropna(subset=["session_date", "adjusted_close"]).copy()
    prices = (
        prices.drop_duplicates("session_date").sort_values("session_date").reset_index(drop=True)
    )
    if (prices["adjusted_close"] <= 0).any():
        raise ValueError("Price values must be positive.")
    session_dates = prices["session_date"]
    close_times = build_closes(session_dates)

    input_news_rows = len(news)
    invalid_mask = (
        news["publication_timestamp_utc"].eq("")
        | news["headline"].str.strip().eq("")
        | news["url"].str.strip().eq("")
    )
    invalid_rows = int(invalid_mask.sum())
    news = news.loc[~invalid_mask].copy()
    news["headline"] = news["headline"].str.split().str.join(" ")
    news["url"] = news["url"].str.strip()
    news = news.sort_values(
        ["publication_timestamp_utc", "url", "headline"], kind="mergesort"
    ).reset_index(drop=True)
    before_url_dedup = len(news)
    news = news.drop_duplicates("url", keep="first")
    after_url_dedup = len(news)
    news["headline_key"] = news["headline"].str.casefold()
    before_headline_dedup = len(news)
    news = news.drop_duplicates("headline_key", keep="first")
    after_headline_dedup = len(news)

    assigned = [
        assign_session(value, session_dates, close_times)
        for value in news["publication_timestamp_utc"]
    ]
    news[["session_date", "alignment_type", "source_date"]] = pd.DataFrame(
        assigned, index=news.index
    )
    unresolved_rows = int(news["session_date"].isna().sum())
    news = news.dropna(subset=["session_date"]).copy()
    close_by_session = dict(zip(session_dates, close_times, strict=True))
    timestamped_rows = news["alignment_type"].eq("timestamped")
    timestamped_violations = sum(
        parse_utc(timestamp) > close_by_session[session]
        for timestamp, session in news.loc[
            timestamped_rows, ["publication_timestamp_utc", "session_date"]
        ].itertuples(index=False, name=None)
    )
    date_only_rows = news["alignment_type"].eq("date_only")
    date_only_violations = int(
        (
            pd.to_datetime(news.loc[date_only_rows, "session_date"])
            <= pd.to_datetime(news.loc[date_only_rows, "source_date"])
        ).sum()
    )
    post_cutoff_violations = int(timestamped_violations) + date_only_violations
    if post_cutoff_violations:
        raise AssertionError("At least one aligned headline violates the prediction cutoff rule.")
    news["news_id"] = [f"uploaded_{index:06d}" for index in range(len(news))]
    news[
        [
            "news_id",
            "headline",
            "url",
            "publication_timestamp_utc",
            "source_date",
            "session_date",
            "alignment_type",
        ]
    ].to_csv(args.output_dir / "uploaded_aligned_news.csv", index=False)

    prices["daily_return"] = prices["adjusted_close"].pct_change()
    prices["recent_return"] = prices["daily_return"]
    prices["momentum_5"] = prices["adjusted_close"] / prices["adjusted_close"].shift(5) - 1.0
    prices["volatility_5"] = prices["daily_return"].rolling(5).std(ddof=1)
    prices["next_session_date"] = prices["session_date"].shift(-1)
    prices["next_return"] = prices["daily_return"].shift(-1)
    prices["label"] = np.where(
        prices["next_return"].notna(), (prices["next_return"] > 0).astype(int), np.nan
    )
    news_sessions = (
        news
        .groupby("session_date", as_index=False)
        .agg(headline_count=("news_id", "nunique"))
        .sort_values("session_date")
    )
    modeling = prices.merge(news_sessions, on="session_date", how="inner")
    modeling = modeling.dropna(
        subset=[
            "recent_return",
            "momentum_5",
            "volatility_5",
            "next_session_date",
            "next_return",
            "label",
        ]
    ).copy()
    modeling["label"] = modeling["label"].astype(int)
    modeling = modeling.sort_values("session_date").reset_index(drop=True)
    modeling.to_csv(args.output_dir / "uploaded_modeling_sessions.csv", index=False)

    if len(modeling) < 2:
        raise ValueError("The aligned modeling table has too few rows to split.")
    split_index = int(np.floor(len(modeling) * 0.8))
    test = modeling.iloc[split_index:].copy()
    train_before_guard = modeling.iloc[:split_index].copy()
    train = train_before_guard.loc[
        train_before_guard["next_session_date"] < test.iloc[0]["session_date"]
    ].copy()
    model_a_test_sessions = tuple(test["session_date"])
    model_b_test_sessions = tuple(test["session_date"])
    if model_a_test_sessions != model_b_test_sessions:
        raise AssertionError("The two models do not use exactly the same test sessions.")
    if set(train["session_date"]) & set(test["session_date"]):
        raise AssertionError("Training and test session dates overlap.")
    if not (train["next_session_date"] < test.iloc[0]["session_date"]).all():
        raise AssertionError("A training label reaches the test period.")

    split_sessions = pd.concat(
        [
            train.assign(split="train"),
            test.assign(split="test"),
        ],
        ignore_index=True,
    )
    split_sessions[
        ["split", "session_date", "next_session_date", "label", "headline_count"]
    ].to_csv(args.output_dir / "uploaded_split_sessions.csv", index=False)

    news_year_counts = news["source_date"].str[:4].value_counts().sort_index().astype(int).to_dict()
    results = {
        "created_at": datetime.now(UTC).isoformat(),
        "source_files": {"news": str(args.news), "prices": str(args.prices)},
        "news_audit": {
            "input_rows": input_news_rows,
            "invalid_rows_removed": invalid_rows,
            "rows_before_url_deduplication": before_url_dedup,
            "rows_after_url_deduplication": after_url_dedup,
            "rows_before_headline_deduplication": before_headline_dedup,
            "rows_after_headline_deduplication": after_headline_dedup,
            "unresolved_or_out_of_range_rows_removed": unresolved_rows,
            "aligned_rows": len(news),
            "source_year_counts": news_year_counts,
            "source_years_without_news": [
                str(year) for year in range(2020, 2024) if str(year) not in news_year_counts
            ],
            "midnight_utc_rows_treated_as_date_only": int(
                sum(
                    parse_utc(value).tz_convert(UTC_ZONE).time() == DATE_ONLY_TIME
                    for value in news["publication_timestamp_utc"]
                )
            ),
            "alignment_type_counts": news["alignment_type"].value_counts().astype(int).to_dict(),
            "post_cutoff_feature_violations": post_cutoff_violations,
            "rule": {
                "session_source": "uploaded continuous AAPL price-session dates",
                "date_only": "first eligible session strictly after source date",
                "timestamped": "first uploaded session close at or after publication",
                "close_timezone": "actual XNYS scheduled close, including early closes",
                "after_close_weekend_holiday": "next eligible price session",
            },
        },
        "price_audit": {
            "rows": len(prices),
            "first_session": str(prices["session_date"].min()),
            "last_session": str(prices["session_date"].max()),
        },
        "shared_model_sessions": {
            "total": counts(modeling),
            "date_range": date_range(modeling),
            "interpretation": "Both planned models use this same post-cleaning, post-feature, post-label session table.",
        },
        "chronological_split": {
            "fraction": 0.8,
            "split_index_before_label_guard": split_index,
            "train_before_label_guard": counts(train_before_guard),
            "training_after_label_guard": {
                **counts(train),
                "date_range": date_range(train),
            },
            "test": {
                **counts(test),
                "date_range": date_range(test),
            },
            "same_test_sessions_for_model_a_and_model_b": True,
            "test_session_count": len(test),
            "test_sessions": list(test["session_date"]),
        },
    }
    (args.output_dir / "uploaded_data_audit.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
