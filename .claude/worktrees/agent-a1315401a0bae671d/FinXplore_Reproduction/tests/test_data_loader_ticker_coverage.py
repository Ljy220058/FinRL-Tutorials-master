import json

import pandas as pd
import pytest

from finxplore.data import FinXploreDataLoader, TECHNICAL_INDICATORS


def make_config():
    return {
        "env": {"start_date": "2020-01-01", "end_date": "2020-01-10"},
        "universe": {"existing": ["AAA", "BBB"], "extended": ["CCC", "LATE"]},
        "agent1": {},
        "agent2": {},
        "interaction": {},
        "system": {"seed": 42},
        "llm": {"enabled": False},
    }


def market_rows(ticker, dates):
    rows = []
    for i, date in enumerate(dates, start=1):
        rows.append(
            {
                "date": date,
                "tic": ticker,
                "open": float(i),
                "high": float(i + 1),
                "low": float(i - 1),
                "close": float(i),
                "volume": 1000,
                "day": 0,
                "pct_change": 0.01,
            }
        )
    return rows


def test_common_trading_window_keeps_late_ticker_and_shifts_start():
    loader = FinXploreDataLoader(make_config())
    existing = pd.DataFrame(
        market_rows("AAA", ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
        + market_rows("BBB", ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
    )
    extended = pd.DataFrame(
        market_rows("CCC", ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
        + market_rows("LATE", ["2020-01-03", "2020-01-06"])
    )

    aligned_existing, aligned_extended = loader._align_to_common_trading_window(existing, extended)

    assert sorted(aligned_existing["tic"].unique()) == ["AAA", "BBB"]
    assert sorted(aligned_extended["tic"].unique()) == ["CCC", "LATE"]
    assert aligned_existing["date"].min() == "2020-01-03"
    assert aligned_extended["date"].min() == "2020-01-03"
    assert aligned_existing.groupby("tic").size().nunique() == 1
    assert aligned_extended.groupby("tic").size().nunique() == 1
    assert not aligned_existing.duplicated(["date", "tic"]).any()
    assert not aligned_extended.duplicated(["date", "tic"]).any()


def test_missing_configured_ticker_raises_clear_error():
    loader = FinXploreDataLoader(make_config())
    df = pd.DataFrame(market_rows("AAA", ["2020-01-01", "2020-01-02"]))

    with pytest.raises(ValueError, match="missing configured tickers.*BBB"):
        loader._assert_ticker_coverage(df, ["AAA", "BBB"], "existing")


def test_download_and_clean_uses_fallback_for_missing_yahoo_ticker(monkeypatch):
    class FakeYahooDownloader:
        def __init__(self, **_kwargs):
            pass

        def fetch_data(self):
            return pd.DataFrame(market_rows("AAA", ["2020-01-01", "2020-01-02"]))

    def fake_fallback(_self, tickers, name):
        assert tickers == ["BBB"]
        assert name == "existing"
        return pd.DataFrame(market_rows("BBB", ["2020-01-01", "2020-01-02"]))

    monkeypatch.setattr("finxplore.data.YahooDownloader", FakeYahooDownloader)
    monkeypatch.setattr("finxplore.data.FinXploreDataLoader._download_from_nasdaq_api", fake_fallback)
    loader = FinXploreDataLoader(make_config())

    df = loader._download_and_clean(["AAA", "BBB"], "existing")

    assert sorted(df["tic"].unique()) == ["AAA", "BBB"]
    assert not df["pct_change"].isna().any()


def test_download_and_clean_can_use_nasdaq_directly(monkeypatch):
    def fake_fallback(_self, tickers, name):
        assert tickers == ["AAA", "BBB"]
        assert name == "existing"
        return pd.DataFrame(
            market_rows("AAA", ["2020-01-01", "2020-01-02"])
            + market_rows("BBB", ["2020-01-01", "2020-01-02"])
        )

    config = make_config()
    config["system"]["market_data_source"] = "nasdaq"
    monkeypatch.setattr("finxplore.data.FinXploreDataLoader._download_from_nasdaq_api", fake_fallback)

    df = FinXploreDataLoader(config)._download_and_clean(["AAA", "BBB"], "existing")

    assert sorted(df["tic"].unique()) == ["AAA", "BBB"]
    assert not df["pct_change"].isna().any()


def test_nasdaq_rows_are_standardized():
    loader = FinXploreDataLoader(make_config())
    rows = [
        {
            "date": "12/29/2023",
            "close": "$192.53",
            "volume": "42,672,150",
            "open": "$193.90",
            "high": "$194.40",
            "low": "$191.725",
        }
    ]

    df = loader._standardize_nasdaq_rows(rows, "AAPL")

    assert df.iloc[0].to_dict() == {
        "date": "2023-12-29",
        "tic": "AAPL",
        "open": 193.9,
        "high": 194.4,
        "low": 191.725,
        "close": 192.53,
        "volume": 42672150.0,
        "day": 4,
    }


def test_nasdaq_rows_drop_unusable_na_volume_rows():
    loader = FinXploreDataLoader(make_config())
    rows = [
        {
            "date": "08/23/2018",
            "close": "16.88",
            "volume": "N/A",
            "open": "16.88",
            "high": "16.88",
            "low": "16.88",
        },
        {
            "date": "08/24/2018",
            "close": "16.90",
            "volume": "1,234",
            "open": "16.88",
            "high": "16.91",
            "low": "16.80",
        },
    ]

    df = loader._standardize_nasdaq_rows(rows, "CPER")

    assert len(df) == 1
    assert df.iloc[0]["date"] == "2018-08-24"


def test_add_features_does_not_call_finrl_clean_data(monkeypatch):
    class FakeFeatureEngineer:
        def __init__(self, **kwargs):
            self.tech_indicator_list = kwargs["tech_indicator_list"]

        def preprocess_data(self, _df):
            raise AssertionError("preprocess_data would drop tickers with incomplete histories")

        def add_technical_indicator(self, df):
            result = df.copy()
            for indicator in self.tech_indicator_list:
                result[indicator] = 1.0
            return result

    monkeypatch.setattr("finxplore.data.FeatureEngineer", FakeFeatureEngineer)
    loader = FinXploreDataLoader(make_config())
    df = pd.DataFrame(
        market_rows("AAA", ["2020-01-01", "2020-01-02"])
        + market_rows("LATE", ["2020-01-02"])
    )

    processed = loader._add_features(df)

    assert sorted(processed["tic"].unique()) == ["AAA", "LATE"]
    assert set(TECHNICAL_INDICATORS).issubset(processed.columns)


def test_add_features_does_not_backfill_future_indicator_values(monkeypatch):
    class FakeFeatureEngineer:
        def __init__(self, **kwargs):
            self.tech_indicator_list = kwargs["tech_indicator_list"]

        def add_technical_indicator(self, df):
            result = df.copy()
            for indicator in self.tech_indicator_list:
                result[indicator] = [None, 7.0]
            return result

    monkeypatch.setattr("finxplore.data.FeatureEngineer", FakeFeatureEngineer)
    loader = FinXploreDataLoader(make_config())
    df = pd.DataFrame(market_rows("AAA", ["2020-01-01", "2020-01-02"]))

    processed = loader._add_features(df)

    first_day = processed.loc[processed["date"] == "2020-01-01"].iloc[0]
    assert first_day[TECHNICAL_INDICATORS[0]] == 0.0


def test_cache_rejects_data_that_starts_after_requested_window(tmp_path):
    loader = FinXploreDataLoader(make_config())
    signature_path = tmp_path / "cache_signature.json"
    expected_signature = loader._build_cache_signature()
    signature_path.write_text(json.dumps(expected_signature), encoding="utf-8")

    def frame(ticker):
        rows = market_rows(ticker, ["2020-01-09", "2020-01-10"])
        df = pd.DataFrame(rows)
        for indicator in TECHNICAL_INDICATORS:
            df[indicator] = 0.0
        return df

    existing = pd.concat([frame("AAA"), frame("BBB")], ignore_index=True)
    extended = pd.concat([frame("CCC"), frame("LATE")], ignore_index=True)

    assert not loader._cache_matches_config(existing, extended, signature_path, expected_signature)
