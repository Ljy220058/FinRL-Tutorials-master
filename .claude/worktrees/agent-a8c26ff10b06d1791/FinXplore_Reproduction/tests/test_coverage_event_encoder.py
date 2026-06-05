import gymnasium as gym
import pandas as pd
import pytest
import torch

from finxplore.agents import FinXploreAgent
from finxplore.encoders import CoverageAwareCandidateEventEncoder, ParameterMatchedMLPEventEncoder
from finxplore.environment import DualUniverseDataset, FinXploreEnv


def _extractor():
    observation_space = gym.spaces.Box(low=-10, high=10, shape=(11,), dtype=float)
    return CoverageAwareCandidateEventEncoder(
        observation_space,
        llm_state_cols=[
            "news_impact_score",
            "confidence",
            "ticker_relevance",
            "no_news_mask",
            "evidence_quality",
            "missing_pattern_id",
        ],
        event_asset_count=1,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
    )


def test_encoder_output_shape_is_stable_for_batch_observations():
    encoder = _extractor()
    obs = torch.zeros((3, 11), dtype=torch.float32)

    out = encoder(obs)

    assert out.shape == (3, 16)


def test_missing_pattern_id_changes_event_embedding_when_numeric_score_matches():
    encoder = _extractor()
    market_prefix = torch.zeros((2, 5), dtype=torch.float32)
    event_state = torch.tensor(
        [
            [0.0, 0.9, 0.9, 0.0, 0.81, 0.0],
            [0.0, 0.9, 0.9, 0.0, 0.81, 2.0],
        ],
        dtype=torch.float32,
    )
    obs = torch.cat([market_prefix, event_state], dim=1)

    out = encoder(obs)

    assert not torch.allclose(out[0], out[1])


def test_flatten_aggregation_preserves_candidate_identity():
    mean_encoder = CoverageAwareCandidateEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(12,), dtype=float),
        llm_state_cols=[
            "news_impact_score",
            "confidence",
            "ticker_relevance",
            "no_news_mask",
            "evidence_quality",
            "missing_pattern_id",
        ],
        event_asset_count=2,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
        aggregation="mean",
    )
    flat_encoder = CoverageAwareCandidateEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(12,), dtype=float),
        llm_state_cols=[
            "news_impact_score",
            "confidence",
            "ticker_relevance",
            "no_news_mask",
            "evidence_quality",
            "missing_pattern_id",
        ],
        event_asset_count=2,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
        aggregation="flatten",
    )

    assert mean_encoder.output_mlp[0].in_features == 8
    assert flat_encoder.output_mlp[0].in_features == 16


def test_parameter_matched_mlp_baseline_preserves_candidate_identity_without_coverage_gate():
    llm_state_cols = [
        "news_impact_score",
        "confidence",
        "ticker_relevance",
        "no_news_mask",
        "evidence_quality",
        "missing_pattern_id",
    ]
    encoder = ParameterMatchedMLPEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(12,), dtype=float),
        llm_state_cols=llm_state_cols,
        event_asset_count=2,
        event_hidden_dim=8,
        output_dim=16,
        aggregation="flatten",
    )
    coverage_encoder = CoverageAwareCandidateEventEncoder(
        gym.spaces.Box(low=-10, high=10, shape=(12,), dtype=float),
        llm_state_cols=llm_state_cols,
        event_asset_count=2,
        pattern_embedding_dim=4,
        event_hidden_dim=8,
        output_dim=16,
        aggregation="flatten",
    )

    obs = torch.zeros((3, 12), dtype=torch.float32)
    out = encoder(obs)
    baseline_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    coverage_params = sum(p.numel() for p in coverage_encoder.parameters() if p.requires_grad)

    assert out.shape == (3, 16)
    assert encoder.output_mlp[0].in_features == 16
    assert baseline_params / coverage_params == pytest.approx(1.0, rel=0.2)
    assert not hasattr(encoder, "pattern_embedding")
    assert not hasattr(encoder, "gate_mlp")


def test_no_news_mask_does_not_collapse_to_neutral_news_representation():
    encoder = _extractor()
    market_prefix = torch.zeros((2, 5), dtype=torch.float32)
    event_state = torch.tensor(
        [
            [0.0, 0.9, 0.9, 0.0, 0.81, 0.0],
            [0.0, 0.9, 0.9, 1.0, 0.0, 3.0],
        ],
        dtype=torch.float32,
    )
    obs = torch.cat([market_prefix, event_state], dim=1)

    out = encoder(obs)

    assert not torch.allclose(out[0], out[1])


def _frame(dates, tickers):
    rows = []
    for ticker_index, ticker in enumerate(tickers):
        for day_index, date in enumerate(dates):
            rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "tic": ticker,
                    "close": 100 + ticker_index + day_index,
                    "pct_change": 0.0 if day_index == 0 else 0.01,
                    "macd": 0.01,
                    "llm_sentiment": 3,
                    "news_impact_score": 0.1,
                    "confidence": 0.8,
                    "ticker_relevance": 0.9,
                    "no_news_mask": 0,
                    "evidence_quality": 0.72,
                    "missing_pattern_id": 0,
                }
            )
    return pd.DataFrame(rows)


def test_agent_wires_coverage_encoder_into_ppo_and_dqn_policies():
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
            "state_cols": [
                "news_impact_score",
                "confidence",
                "ticker_relevance",
                "no_news_mask",
                "evidence_quality",
                "missing_pattern_id",
            ],
        },
        "encoder": {
            "type": "parameter_matched_mlp",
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

    assert isinstance(agent.agent_ppo.policy.features_extractor, ParameterMatchedMLPEventEncoder)
    assert isinstance(agent.agent_dqn.q_net.features_extractor, ParameterMatchedMLPEventEncoder)
    assert agent.agent_ppo.policy.features_extractor.aggregation == "mean"
    assert agent.agent_dqn.q_net.features_extractor.aggregation == "flatten"
