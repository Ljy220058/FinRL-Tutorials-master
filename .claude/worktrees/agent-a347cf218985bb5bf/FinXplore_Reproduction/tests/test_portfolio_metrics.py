from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from finxplore import agents
from finxplore.environment import FinXploreEnv
from finxplore.evaluation import _max_drawdown_from_wealth, _wealth_curve, analyze_results


def test_max_drawdown_uses_compounded_wealth_curve():
    returns = pd.Series([0.10, -0.10, -0.10])

    wealth = _wealth_curve(returns)

    assert list(np.round(wealth.to_numpy(), 3)) == [1.1, 0.99, 0.891]
    assert _max_drawdown_from_wealth(wealth) == pytest.approx(-0.19)


def test_analyze_results_reports_compounded_max_drawdown(tmp_path):
    results = pd.DataFrame(
        {
            "portfolio_return": [0.10, -0.10, -0.10],
            "delta_sr": [0.0, 0.1, -0.1],
            "accept": [False, True, False],
            "selected_asset": ["GLD", "GLD", "USO"],
        }
    )

    report = analyze_results(results, output_dir=tmp_path)

    assert "- Max Drawdown: -19.0000%" in report


def test_environment_risk_drawdown_uses_compounded_wealth_curve():
    env = object.__new__(FinXploreEnv)

    assert env._max_drawdown([0.10, -0.10, -0.10]) == pytest.approx(-0.19)


def test_agent_net_arch_comes_from_config(monkeypatch):
    captured = {}

    def fake_ppo(*_args, **kwargs):
        captured["ppo"] = kwargs["policy_kwargs"]
        return SimpleNamespace()

    def fake_dqn(*_args, **kwargs):
        captured["dqn"] = kwargs["policy_kwargs"]
        return SimpleNamespace()

    monkeypatch.setattr(agents, "PPO", fake_ppo)
    monkeypatch.setattr(agents, "DQN", fake_dqn)
    agent = object.__new__(agents.FinXploreAgent)
    agent.config = {
        "system": {"seed": 42},
        "agent1": {
            "learning_rate": 0.0003,
            "n_steps": 8,
            "batch_size": 4,
            "gamma": 0.99,
            "clip_range": 0.2,
            "net_arch": [32, 16],
        },
        "agent2": {
            "learning_rate": 0.0001,
            "buffer_size": 100,
            "learning_starts": 1,
            "batch_size": 4,
            "tau": 1.0,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "target_update_interval": 10,
            "exploration_fraction": 0.1,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.01,
            "net_arch": [64],
        },
    }
    agent.env = SimpleNamespace(action_space_dqn="action", observation_space_dqn="obs")

    agent._build_ppo_agent("cpu")
    agent._build_dqn_agent("cpu")

    assert captured["ppo"]["net_arch"] == {"pi": [32, 16], "vf": [32, 16]}
    assert captured["dqn"]["net_arch"] == [64]
