import gymnasium as gym
import pandas as pd
import torch
from stable_baselines3.common.torch_layers import FlattenExtractor

from finxplore.agents import FinXploreAgent
from finxplore.encoders import CoverageFiLMCandidateEventEncoder
from finxplore.environment import DualUniverseDataset, FinXploreEnv


FILM_STATE_COLS = [
    "news_impact_score",
    "confidence",
    "ticker_relevance",
    "no_news_mask",
    "evidence_quality",
    "effective_news_impact",
    "missing_pattern_id",
    "confidence_bin",
    "relevance_bin",
    "days_since_last_news",
    "days_since_last_news_bin",
]


def _film_encoder(event_asset_count=1, aggregation="flatten"):
    return CoverageFiLMCandidateEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(5 + event_asset_count * len(FILM_STATE_COLS),), dtype=float),
        llm_state_cols=FILM_STATE_COLS,
        event_asset_count=event_asset_count,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
        aggregation=aggregation,
    )


def test_film_components_have_matching_feature_dimensions():
    encoder = _film_encoder()
    event_matrix = torch.zeros((3, 1, len(FILM_STATE_COLS)), dtype=torch.float32)

    news_content_emb, gamma, beta, film_event_emb = encoder.compute_film_components(event_matrix)

    assert news_content_emb.shape == gamma.shape == beta.shape == film_event_emb.shape
    assert film_event_emb.shape == (3, 1, 8)


def test_neutral_news_and_no_news_do_not_collapse_when_score_is_zero():
    encoder = _film_encoder()
    prefix = torch.zeros((2, 5), dtype=torch.float32)
    event_state = torch.tensor(
        [
            [0.0, 0.9, 0.9, 0.0, 0.81, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0],
            [0.0, 0.9, 0.9, 1.0, 0.0, 0.0, 3.0, 2.0, 2.0, 11.0, 3.0],
        ],
        dtype=torch.float32,
    )
    obs = torch.cat([prefix, event_state], dim=1)

    out = encoder(obs)

    assert not torch.allclose(out[0], out[1])


def test_changing_coverage_pattern_changes_gamma_or_beta():
    encoder = _film_encoder()
    event_matrix = torch.tensor(
        [
            [[0.3, 0.9, 0.9, 0.0, 0.81, 0.243, 0.0, 2.0, 2.0, 0.0, 0.0]],
            [[0.3, 0.9, 0.9, 1.0, 0.0, 0.0, 3.0, 2.0, 2.0, 11.0, 3.0]],
        ],
        dtype=torch.float32,
    )

    _, gamma, beta, _ = encoder.compute_film_components(event_matrix)

    assert (not torch.allclose(gamma[0], gamma[1])) or (not torch.allclose(beta[0], beta[1]))


def test_no_news_mask_blocks_content_from_valid_high_confidence_treatment():
    encoder = _film_encoder()
    event_matrix = torch.tensor(
        [
            [[0.8, 0.9, 0.9, 0.0, 0.81, 0.648, 0.0, 2.0, 2.0, 0.0, 0.0]],
            [[0.8, 0.9, 0.9, 1.0, 0.0, 0.0, 3.0, 2.0, 2.0, 11.0, 3.0]],
        ],
        dtype=torch.float32,
    )

    news_content_emb, _, _, film_event_emb = encoder.compute_film_components(event_matrix)

    assert not torch.allclose(news_content_emb[0], news_content_emb[1])
    assert not torch.allclose(film_event_emb[0], film_event_emb[1])


def test_film_flatten_aggregation_preserves_candidate_identity():
    mean_encoder = _film_encoder(event_asset_count=2, aggregation="mean")
    flat_encoder = _film_encoder(event_asset_count=2, aggregation="flatten")

    assert mean_encoder.output_mlp[0].in_features == 5 + 8
    assert flat_encoder.output_mlp[0].in_features == 5 + 16


def test_film_encoder_understands_dual_view_candidate_aliases():
    candidate_cols = [
        "candidate_effective_news_impact",
        "candidate_evidence_quality",
        "candidate_missing_pattern_id",
        "candidate_no_news_mask",
    ]
    encoder = CoverageFiLMCandidateEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(5 + len(candidate_cols),), dtype=float),
        llm_state_cols=candidate_cols,
        event_asset_count=1,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
        aggregation="flatten",
    )
    event_matrix = torch.tensor(
        [
            [[0.216, 0.72, 0.0, 0.0]],
            [[0.0, 0.0, 3.0, 1.0]],
        ],
        dtype=torch.float32,
    )

    _, gamma, beta, film_event_emb = encoder.compute_film_components(event_matrix)

    assert not torch.allclose(gamma[0], gamma[1]) or not torch.allclose(beta[0], beta[1])
    assert not torch.allclose(film_event_emb[0], film_event_emb[1])


def _frame(dates, tickers):
    rows = []
    for ticker_index, ticker in enumerate(tickers):
        for day_index, date in enumerate(dates):
            no_news = 1 if day_index % 3 else 0
            confidence = 0.0 if no_news else 0.8
            relevance = 0.0 if no_news else 0.9
            evidence = confidence * relevance * (1 - no_news)
            score = 0.1 if not no_news else 0.0
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "tic": ticker,
                    "close": 100 + ticker_index + day_index,
                    "pct_change": 0.0 if day_index == 0 else 0.01,
                    "macd": 0.01,
                    "llm_sentiment": 3,
                    "news_impact_score": score,
                    "confidence": confidence,
                    "ticker_relevance": relevance,
                    "no_news_mask": no_news,
                    "evidence_quality": evidence,
                    "effective_news_impact": score * evidence,
                    "missing_pattern_id": 3 if no_news else 0,
                    "confidence_bin": 0 if no_news else 2,
                    "relevance_bin": 0 if no_news else 2,
                    "days_since_last_news": 1 if no_news else 0,
                    "days_since_last_news_bin": 1 if no_news else 0,
                }
            )
    return pd.DataFrame(rows)


def test_agent_wires_film_encoder_into_ppo_and_dqn_policies():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(_frame(dates, ["AAA", "BBB"]), _frame(dates, ["CCC"]))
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
        "agent1": {
            "learning_rate": 0.0003,
            "n_steps": 8,
            "batch_size": 4,
            "gamma": 0.99,
            "clip_range": 0.2,
            "net_arch": [16],
        },
        "agent2": {
            "learning_rate": 0.0001,
            "buffer_size": 100,
            "learning_starts": 10,
            "batch_size": 4,
            "tau": 1.0,
            "gamma": 0.99,
            "train_freq": 4,
            "gradient_steps": 1,
            "target_update_interval": 10,
            "exploration_fraction": 0.1,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
            "net_arch": [16],
        },
        "llm": {
            "enabled": True,
            "sentiment_col": "llm_sentiment",
            "include_existing_state": True,
            "include_extended_state": True,
            "state_cols": FILM_STATE_COLS,
        },
        "encoder": {
            "type": "coverage_film_candidate",
            "pattern_embedding_dim": 4,
            "event_hidden_dim": 8,
            "output_dim": 16,
            "ppo_aggregation": "mean",
            "dqn_aggregation": "flatten",
        },
        "system": {"seed": 42, "device": "cpu"},
    }
    env = FinXploreEnv(dataset, config)

    agent = FinXploreAgent(config, env)

    assert isinstance(agent.agent_ppo.policy.features_extractor, CoverageFiLMCandidateEventEncoder)
    assert isinstance(agent.agent_dqn.q_net.features_extractor, CoverageFiLMCandidateEventEncoder)
    assert agent.agent_ppo.policy.features_extractor.aggregation == "mean"
    assert agent.agent_dqn.q_net.features_extractor.aggregation == "flatten"


def test_agent_skips_ppo_film_encoder_when_existing_event_state_is_disabled():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(_frame(dates, ["AAA", "BBB"]), _frame(dates, ["CCC"]))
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
        "agent1": {
            "learning_rate": 0.0003,
            "n_steps": 8,
            "batch_size": 4,
            "gamma": 0.99,
            "clip_range": 0.2,
            "net_arch": [16],
        },
        "agent2": {
            "learning_rate": 0.0001,
            "buffer_size": 100,
            "learning_starts": 10,
            "batch_size": 4,
            "tau": 1.0,
            "gamma": 0.99,
            "train_freq": 4,
            "gradient_steps": 1,
            "target_update_interval": 10,
            "exploration_fraction": 0.1,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
            "net_arch": [16],
        },
        "llm": {
            "enabled": True,
            "sentiment_col": "llm_sentiment",
            "include_existing_state": False,
            "include_extended_state": True,
            "state_cols": FILM_STATE_COLS,
        },
        "encoder": {
            "type": "coverage_film_candidate",
            "pattern_embedding_dim": 4,
            "event_hidden_dim": 8,
            "output_dim": 16,
            "ppo_aggregation": "mean",
            "dqn_aggregation": "flatten",
        },
        "system": {"seed": 42, "device": "cpu"},
    }
    env = FinXploreEnv(dataset, config)

    agent = FinXploreAgent(config, env)

    assert isinstance(agent.agent_ppo.policy.features_extractor, FlattenExtractor)
    assert isinstance(agent.agent_dqn.q_net.features_extractor, CoverageFiLMCandidateEventEncoder)
