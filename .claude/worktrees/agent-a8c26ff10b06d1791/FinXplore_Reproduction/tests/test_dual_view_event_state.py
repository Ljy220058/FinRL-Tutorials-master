import numpy as np
import pandas as pd
import pytest

from finxplore.agents import FinXploreAgent
from finxplore.environment import DualAgentAction, DualUniverseDataset, FinXploreEnv


def _build_market_frame(dates, tickers):
    rows = []
    for tic_idx, tic in enumerate(tickers):
        base = 100.0 + tic_idx * 10.0
        for day_idx, date in enumerate(dates):
            close = base + day_idx * (1.0 + tic_idx * 0.1)
            prev_close = base + (day_idx - 1) * (1.0 + tic_idx * 0.1) if day_idx > 0 else close
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "tic": tic,
                    "close": close,
                    "pct_change": 0.0 if day_idx == 0 else close / prev_close - 1.0,
                    "macd": 0.01 * day_idx,
                }
            )
    return pd.DataFrame(rows)


def _with_event_columns(frame, values_by_ticker):
    enriched = frame.copy()
    for tic, values in values_by_ticker.items():
        mask = enriched["tic"] == tic
        score = values["news_impact_score"]
        confidence = values["confidence"]
        relevance = values["ticker_relevance"]
        no_news = values["no_news_mask"]
        evidence_quality = confidence * relevance * (1.0 - no_news)
        effective_news_impact = score * evidence_quality
        enriched.loc[mask, "llm_sentiment"] = values.get("llm_sentiment", 4)
        enriched.loc[mask, "news_impact_score"] = score
        enriched.loc[mask, "confidence"] = confidence
        enriched.loc[mask, "ticker_relevance"] = relevance
        enriched.loc[mask, "no_news_mask"] = no_news
        enriched.loc[mask, "evidence_quality"] = evidence_quality
        enriched.loc[mask, "effective_news_impact"] = effective_news_impact
        enriched.loc[mask, "missing_pattern_id"] = values["missing_pattern_id"]
    return enriched


def _build_dual_view_env():
    dates = pd.bdate_range("2021-01-01", periods=15)
    existing = _with_event_columns(
        _build_market_frame(dates, ["AAA", "BBB"]),
        {
            "AAA": {
                "news_impact_score": 0.2,
                "confidence": 0.5,
                "ticker_relevance": 0.5,
                "no_news_mask": 0.0,
                "missing_pattern_id": 0.0,
            },
            "BBB": {
                "news_impact_score": -0.4,
                "confidence": 0.8,
                "ticker_relevance": 0.5,
                "no_news_mask": 0.0,
                "missing_pattern_id": 0.0,
            },
        },
    )
    extended = _with_event_columns(
        _build_market_frame(dates, ["CCC", "DDD"]),
        {
            "CCC": {
                "news_impact_score": 0.0,
                "confidence": 0.0,
                "ticker_relevance": 0.0,
                "no_news_mask": 1.0,
                "missing_pattern_id": 3.0,
            },
            "DDD": {
                "news_impact_score": 0.3,
                "confidence": 0.9,
                "ticker_relevance": 0.8,
                "no_news_mask": 0.0,
                "missing_pattern_id": 0.0,
            },
        },
    )
    config = {
        "env": {
            "window_size": 5,
            "transaction_cost_pct": 0.0,
            "reward_scaling": 1.0,
            "include_returns_in_state": True,
            "include_covariance_in_state": False,
            "include_agent_context_state": False,
            "ppo_action_includes_kappa": False,
        },
        "interaction": {"kappa": 0.1, "min_window": 5, "reward_type": "delta_sharpe"},
        "llm": {
            "enabled": True,
            "event_view_mode": "dual_view",
            "sentiment_col": "llm_sentiment",
            "include_existing_state": True,
            "include_extended_state": True,
            "enable_ppo_modulation": False,
            "state_cols": [
                "news_impact_score",
                "confidence",
                "ticker_relevance",
                "no_news_mask",
                "evidence_quality",
                "effective_news_impact",
                "missing_pattern_id",
            ],
            "dqn_reward_eta": 0.0,
        },
    }
    return FinXploreEnv(DualUniverseDataset(existing_df=existing, extended_df=extended), config)


def test_dual_view_adds_portfolio_event_summary_to_ppo_observation():
    env = _build_dual_view_env()

    (obs_ppo, _), _ = env.reset()

    expected_effective = np.array([0.2 * 0.5 * 0.5, -0.4 * 0.8 * 0.5], dtype=np.float32)
    expected_summary = np.array(
        [
            expected_effective.mean(),
            1.0,
            np.array([0.5 * 0.5, 0.8 * 0.5], dtype=np.float32).mean(),
            expected_effective.std(),
        ],
        dtype=np.float32,
    )
    assert obs_ppo.shape == (10,)
    assert np.allclose(obs_ppo[-4:], expected_summary)


def test_dual_view_adds_candidate_event_evidence_to_dqn_observation():
    env = _build_dual_view_env()

    (obs_ppo, obs_dqn), _ = env.reset()

    expected_candidate_view = np.array(
        [
            0.0,
            0.0,
            3.0,
            1.0,
            0.3 * 0.9 * 0.8,
            0.9 * 0.8,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )
    assert obs_dqn.shape == (20,)
    assert np.allclose(obs_dqn[: obs_ppo.shape[0]], obs_ppo)
    assert np.allclose(obs_dqn[-8:], expected_candidate_view)


def test_dual_view_ppo_and_dqn_event_views_are_not_identical():
    env = _build_dual_view_env()

    (obs_ppo, obs_dqn), _ = env.reset()

    ppo_event_view = obs_ppo[-4:]
    dqn_candidate_view = obs_dqn[-8:]
    assert dqn_candidate_view.shape[0] != ppo_event_view.shape[0]
    assert not np.allclose(dqn_candidate_view[:4], ppo_event_view)


def test_dual_view_step_info_records_portfolio_and_selected_candidate_evidence():
    env = _build_dual_view_env()

    _, _, _, _, info = env.step(DualAgentAction(ppo=np.array([0.5, 0.5], dtype=np.float32), dqn=1))

    assert info["portfolio_event_exposure"] == pytest.approx((0.2 * 0.5 * 0.5 + -0.4 * 0.8 * 0.5) / 2.0)
    assert info["news_coverage_density"] == pytest.approx(1.0)
    assert info["average_evidence_quality"] == pytest.approx((0.5 * 0.5 + 0.8 * 0.5) / 2.0)
    assert info["event_dispersion"] == pytest.approx(np.std([0.2 * 0.5 * 0.5, -0.4 * 0.8 * 0.5]))
    assert info["selected_effective_news_impact"] == pytest.approx(0.3 * 0.9 * 0.8)
    assert info["selected_evidence_quality"] == pytest.approx(0.9 * 0.8)
    assert info["selected_missing_pattern_id"] == pytest.approx(0.0)
    assert info["selected_no_news_mask"] == pytest.approx(0.0)


def test_step_result_preserves_dual_view_event_diagnostics():
    agent = object.__new__(FinXploreAgent)
    info = {
        "date": "2021-01-01",
        "portfolio_return": 0.01,
        "delta_sr": 0.2,
        "accept": True,
        "selected_asset": "DDD",
        "portfolio_event_exposure": -0.055,
        "news_coverage_density": 1.0,
        "average_evidence_quality": 0.325,
        "event_dispersion": 0.105,
        "selected_effective_news_impact": 0.216,
        "selected_evidence_quality": 0.72,
        "selected_missing_pattern_id": 0.0,
        "selected_no_news_mask": 0.0,
    }

    result = agent._build_step_result(info, reward_ppo=0.3, reward_dqn=0.2)

    for key in (
        "portfolio_event_exposure",
        "news_coverage_density",
        "average_evidence_quality",
        "event_dispersion",
        "selected_effective_news_impact",
        "selected_evidence_quality",
        "selected_missing_pattern_id",
        "selected_no_news_mask",
    ):
        assert result[key] == pytest.approx(info[key])


def test_dual_view_encoder_policy_applies_only_to_dqn_candidate_tail():
    env = _build_dual_view_env()
    agent = object.__new__(FinXploreAgent)
    agent.env = env
    agent.config = {
        "llm": {
            "event_view_mode": "dual_view",
            "include_existing_state": True,
            "include_extended_state": True,
        },
        "encoder": {
            "type": "coverage_film_candidate",
            "llm_state_cols": [
                "candidate_effective_news_impact",
                "candidate_evidence_quality",
                "candidate_missing_pattern_id",
                "candidate_no_news_mask",
            ],
            "event_hidden_dim": 32,
            "output_dim": 64,
            "dqn_aggregation": "flatten",
        },
    }

    assert agent._encoder_policy_kwargs("ppo") == {}
    dqn_kwargs = agent._encoder_policy_kwargs("dqn")

    assert dqn_kwargs["features_extractor_kwargs"]["event_asset_count"] == env.n_extended
    assert dqn_kwargs["features_extractor_kwargs"]["llm_state_cols"] == [
        "candidate_effective_news_impact",
        "candidate_evidence_quality",
        "candidate_missing_pattern_id",
        "candidate_no_news_mask",
    ]
