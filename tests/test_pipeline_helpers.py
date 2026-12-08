"""Small offline checks for the final-project feature and alignment helpers."""

from __future__ import annotations

import pandas as pd
from scripts.clean_and_align import assign_session, build_uploaded_session_lookup, find_column
from scripts.download_data import parse_source_date
from scripts.run_analysis import load_prices


def test_date_only_news_moves_strictly_after_the_calendar_date() -> None:
    session_dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    closes = pd.DatetimeIndex(
        ["2020-01-02 21:00:00+00:00", "2020-01-03 21:00:00+00:00"]
    )
    assert assign_session("2020-01-02", session_dates, closes) == "2020-01-03"
    assert assign_session("2020-01-02T00:00:00Z", session_dates, closes) == "2020-01-03"


def test_uploaded_news_date_column_is_supported() -> None:
    frame = pd.DataFrame(columns=["publication_timestamp_utc"])
    assert find_column(frame, ("published_at", "publication_timestamp_utc")) == "publication_timestamp_utc"


def test_early_close_is_used_as_publication_cutoff(tmp_path) -> None:
    price_path = tmp_path / "prices.csv"
    pd.DataFrame({"Date": ["2023-11-24", "2023-11-27"],
                  "Adj Close": [189.97, 189.79]}).to_csv(price_path, index=False)
    sessions, closes = build_uploaded_session_lookup(price_path)
    assert closes[0] == pd.Timestamp("2023-11-24T18:00:00Z")
    assert assign_session("2023-11-24T19:00:00Z", sessions, closes) == "2023-11-27"


def test_fnspid_utc_date_format_is_parsed() -> None:
    parsed = parse_source_date("2020-06-05 06:30:54 UTC")
    assert parsed is not None
    assert parsed.isoformat() == "2020-06-05T06:30:54+00:00"


def test_after_close_news_moves_to_the_next_session() -> None:
    session_dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03"])
    closes = pd.DatetimeIndex(
        ["2020-01-02 21:00:00+00:00", "2020-01-03 21:00:00+00:00"]
    )
    assert assign_session("2020-01-02T17:00:00-05:00", session_dates, closes) == "2020-01-03"


def test_price_features_use_previous_sessions(tmp_path) -> None:
    prices = pd.DataFrame(
        {
            "session_date": pd.date_range("2020-01-01", periods=8, freq="D").strftime("%Y-%m-%d"),
            "adjusted_close": [100, 101, 100, 102, 103, 104, 103, 105],
        }
    )
    path = tmp_path / "prices.csv"
    prices.to_csv(path, index=False)
    result = load_prices(path)
    assert result.loc[5, "momentum_5"] == result.loc[5, "adjusted_close"] / result.loc[0, "adjusted_close"] - 1
    assert pd.isna(result.loc[0, "volatility_5"])
    assert result.loc[5, "next_session_date"] == "2020-01-07"
