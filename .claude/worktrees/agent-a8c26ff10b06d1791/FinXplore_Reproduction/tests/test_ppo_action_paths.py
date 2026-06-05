from types import SimpleNamespace

import numpy as np
import pytest
import torch

from finxplore.agents import FinXploreAgent
from finxplore.environment import DualAgentAction


class _FakeGaussian:
    def __init__(self, mean: torch.Tensor, sample_tensor: torch.Tensor):
        self.mean = mean
        self._sample_tensor = sample_tensor

    def sample(self):
        return self._sample_tensor


class _FakeDistributionWrapper:
    def __init__(self, mean: torch.Tensor, sample_tensor: torch.Tensor):
        self.distribution = _FakeGaussian(mean=mean, sample_tensor=sample_tensor)

    def log_prob(self, action_tensor):
        return torch.tensor(-0.5, device=action_tensor.device)


class _FakePPOPolicy:
    def __init__(self, mean: torch.Tensor, sample_tensor: torch.Tensor):
        self._mean = mean
        self._sample_tensor = sample_tensor

    def get_distribution(self, obs_tensor):
        return _FakeDistributionWrapper(self._mean, self._sample_tensor)

    def predict_values(self, obs_tensor):
        return torch.tensor([[1.25]], device=obs_tensor.device)


class _FakePPOModel:
    def __init__(self, mean: torch.Tensor, sample_tensor: torch.Tensor):
        self.device = torch.device("cpu")
        self.policy = _FakePPOPolicy(mean, sample_tensor)
        self.predict_called = False

    def predict(self, state, deterministic=True):
        self.predict_called = True
        raise AssertionError("predict() should not be used by the baseline action path")


class _FakeDQNModel:
    def __init__(self):
        self.exploration_rate = 0.0
        self.action_space = SimpleNamespace(sample=lambda: 0)
        self.device = torch.device("cpu")
        self.q_net = lambda obs_tensor: torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)

    def predict(self, state, deterministic=True):
        return 0, None


class _OneStepEvalEnv:
    def __init__(self):
        self.dataset = SimpleNamespace(dates=["2021-01-01", "2021-01-04"])

    def reset(self):
        obs = (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3, 0.4], dtype=np.float32),
        )
        return obs, {}

    def step(self, action):
        info = {
            "date": "2021-01-01",
            "decision_date": "2020-12-31",
            "return_date": "2021-01-01",
            "next_state_date": "2021-01-04",
            "portfolio_return": 0.01,
            "reward_dqn": 0.02,
            "delta_sr": 0.03,
            "accept": True,
            "selected_sentiment": 3.0,
            "selected_asset": "CCC",
        }
        next_obs = (
            np.array([0.5, 0.6], dtype=np.float32),
            np.array([0.7, 0.8], dtype=np.float32),
        )
        return next_obs, 0.01, True, False, info


def _make_agent_for_action_path_tests():
    agent = object.__new__(FinXploreAgent)
    agent.llm_enabled = False
    agent.llm_dqn_q_bias_beta = 0.0
    mean = torch.tensor([[-2.0, 4.0]], dtype=torch.float32)
    sample_tensor = torch.tensor([[-9.0, 9.0]], dtype=torch.float32)
    agent.agent_ppo = _FakePPOModel(mean=mean, sample_tensor=sample_tensor)
    agent.agent_dqn = _FakeDQNModel()
    agent.get_ppo_value = lambda state: 1.25
    return agent


def test_deterministic_ppo_path_uses_policy_mean_not_predict():
    agent = _make_agent_for_action_path_tests()

    dual_action, log_prob, value = agent._sample_dual_action(
        np.array([0.1, 0.2], dtype=np.float32),
        np.array([0.3, 0.4], dtype=np.float32),
        deterministic=True,
    )

    assert np.allclose(dual_action.ppo, [-2.0, 4.0])
    assert log_prob == pytest.approx(0.0)
    assert value == pytest.approx(1.25)
    assert agent.agent_ppo.predict_called is False


def test_evaluate_uses_shared_dual_action_path():
    agent = _make_agent_for_action_path_tests()
    agent.env = _OneStepEvalEnv()
    calls = []

    def fake_sample_dual_action(state_ppo, state_dqn, deterministic=False):
        calls.append(deterministic)
        return DualAgentAction(ppo=np.array([0.25, 0.75], dtype=np.float32), dqn=0), 0.0, 1.25

    agent._sample_dual_action = fake_sample_dual_action
    agent._extract_dual_rewards = FinXploreAgent._extract_dual_rewards.__get__(agent, FinXploreAgent)
    agent._build_step_result = FinXploreAgent._build_step_result.__get__(agent, FinXploreAgent)

    results = agent.evaluate(total_timesteps=1)

    assert calls == [True]
    assert len(results) == 1
    assert results[0]["selected_asset"] == "CCC"


def test_dqn_q_bias_uses_gated_llm_prior_when_enabled():
    agent = _make_agent_for_action_path_tests()
    agent.llm_enabled = True
    agent.llm_dqn_q_bias_beta = 0.02
    agent.env = SimpleNamespace(get_extended_llm_prior=lambda: np.array([0.0, 0.0, 20.0], dtype=np.float32))

    action = agent._select_dqn_action(np.array([0.3, 0.4], dtype=np.float32), deterministic=True)

    assert action == 2


def test_dqn_q_bias_falls_back_to_predict_when_prior_shape_mismatches():
    agent = _make_agent_for_action_path_tests()
    agent.llm_enabled = True
    agent.llm_dqn_q_bias_beta = 0.02
    agent.env = SimpleNamespace(get_extended_llm_prior=lambda: np.array([1.0], dtype=np.float32))

    action = agent._select_dqn_action(np.array([0.3, 0.4], dtype=np.float32), deterministic=True)

    assert action == 0
