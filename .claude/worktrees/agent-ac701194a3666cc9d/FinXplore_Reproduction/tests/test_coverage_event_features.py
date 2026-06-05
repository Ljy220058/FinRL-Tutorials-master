import pandas as pd
import pytest

from finxplore.data import FinXploreDataLoader, add_coverage_event_features


def test_evidence_quality_uses_confidence_relevance_and_news_coverage():
    frame = pd.DataFrame(
        {
            "news_impact_score": [0.2, 0.2],
            "confidence": [0.8, 0.8],
            "ticker_relevance": [0.5, 0.5],
            "no_news_mask": [0, 1],
        }
    )

    enriched = add_coverage_event_features(frame)

    assert enriched.loc[0, "evidence_quality"] == pytest.approx(0.4)
    assert enriched.loc[1, "evidence_quality"] == pytest.approx(0.0)


def test_effective_news_impact_preserves_neutral_news_as_different_from_no_news():
    frame = pd.DataFrame(
        {
            "news_impact_score": [-0.6, 0.0, 0.0],
            "confidence": [1.0, 0.9, 0.9],
            "ticker_relevance": [0.5, 0.9, 0.9],
            "no_news_mask": [0, 0, 1],
        }
    )

    enriched = add_coverage_event_features(frame)

    assert enriched.loc[0, "effective_news_impact"] == pytest.approx(-0.3)
    assert enriched.loc[1, "effective_news_impact"] == pytest.approx(0.0)
    assert enriched.loc[2, "effective_news_impact"] == pytest.approx(0.0)
    assert enriched.loc[1, "missing_pattern_id"] == 0
    assert enriched.loc[2, "missing_pattern_id"] == 3


def test_missing_pattern_id_orders_no_news_before_low_quality_cases():
    frame = pd.DataFrame(
        {
            "news_impact_score": [0.1, 0.1, 0.1, 0.1],
            "confidence": [0.8, 0.4, 0.8, 0.4],
            "ticker_relevance": [0.8, 0.8, 0.4, 0.4],
            "no_news_mask": [0, 0, 0, 1],
        }
    )

    enriched = add_coverage_event_features(frame, min_confidence=0.5, min_relevance=0.5)

    assert enriched["missing_pattern_id"].tolist() == [0, 1, 2, 3]


def test_loader_derives_effective_score_from_base_policy_columns(tmp_path):
    policy_path = tmp_path / "llm_panel.csv"
    pd.DataFrame(
        {
            "date": ["2021-01-01"],
            "tic": ["AAA"],
            "llm_sentiment": [3],
            "news_impact_score": [-0.6],
            "confidence": [1.0],
            "ticker_relevance": [0.5],
            "no_news_mask": [0],
        }
    ).to_csv(policy_path, index=False)
    loader = FinXploreDataLoader(
        {
            "env": {"start_date": "2021-01-01", "end_date": "2021-01-02"},
            "universe": {"existing": ["AAA"], "extended": ["BBB"]},
            "llm": {
                "enabled": True,
                "state_cols": ["effective_news_impact", "evidence_quality", "no_news_mask"],
                "policy_sentiment_path": str(policy_path),
            },
        }
    )
    market_frame = pd.DataFrame({"date": ["2021-01-01"], "tic": ["AAA"], "close": [100], "pct_change": [0.0]})

    merged = loader._merge_llm_policy_sentiment(market_frame)

    assert merged.loc[0, "evidence_quality"] == pytest.approx(0.5)
    assert merged.loc[0, "effective_news_impact"] == pytest.approx(-0.3)


def test_days_since_last_news_uses_only_past_ticker_history():
    frame = pd.DataFrame(
        {
            "date": [
                "2021-01-01",
                "2021-01-04",
                "2021-01-05",
                "2021-01-06",
                "2021-01-01",
                "2021-01-04",
            ],
            "tic": ["AAA", "AAA", "AAA", "AAA", "BBB", "BBB"],
            "news_impact_score": [0.2, 0.0, 0.0, -0.1, 0.0, 0.3],
            "confidence": [0.8, 0.0, 0.0, 0.7, 0.0, 0.9],
            "ticker_relevance": [0.9, 0.0, 0.0, 0.8, 0.0, 0.9],
            "no_news_mask": [0, 1, 1, 0, 1, 0],
        }
    )

    enriched = add_coverage_event_features(frame)

    assert enriched.loc[0:3, "days_since_last_news"].tolist() == [0, 1, 2, 0]
    assert enriched.loc[4:5, "days_since_last_news"].tolist() == [1, 0]


def test_coverage_pattern_bins_are_stable_and_documented():
    frame = pd.DataFrame(
        {
            "news_impact_score": [0.0, 0.0, 0.0, 0.0],
            "confidence": [0.2, 0.5, 0.9, 0.9],
            "ticker_relevance": [0.2, 0.5, 0.9, 0.9],
            "no_news_mask": [0, 0, 0, 1],
        }
    )

    enriched = add_coverage_event_features(frame)
    enriched.loc[0, "days_since_last_news"] = 0
    enriched.loc[1, "days_since_last_news"] = 2
    enriched.loc[2, "days_since_last_news"] = 7
    enriched.loc[3, "days_since_last_news"] = 11
    enriched = add_coverage_event_features(enriched)

    assert enriched["confidence_bin"].tolist() == [0, 1, 2, 2]
    assert enriched["relevance_bin"].tolist() == [0, 1, 2, 2]
    assert enriched["days_since_last_news_bin"].tolist() == [0, 1, 2, 3]
