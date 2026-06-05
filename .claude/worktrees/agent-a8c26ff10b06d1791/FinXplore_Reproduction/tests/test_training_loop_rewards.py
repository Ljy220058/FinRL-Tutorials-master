import numpy as np
import pytest

from finxplore.agents import FinXploreAgent
from finxplore.environment import DualAgentAction


def test_extract_dual_rewards_prefers_explicit_dual_rewards():
    agent = object.__new__(FinXploreAgent)

    reward_ppo, reward_dqn = agent._extract_dual_rewards(
        {"dual_rewards": {"ppo": 1.5, "dqn": -0.25}, "reward_dqn": 99.0, "delta_sr": 88.0},
        reward_ppo=3.0,
    )

    assert reward_ppo == pytest.approx(1.5)
    assert reward_dqn == pytest.approx(-0.25)


def test_extract_dual_rewards_keeps_legacy_fallback():
    agent = object.__new__(FinXploreAgent)

    reward_ppo, reward_dqn = agent._extract_dual_rewards(
        {"reward_dqn": 0.75, "delta_sr": 0.5},
        reward_ppo=2.0,
    )

    assert reward_ppo == pytest.approx(2.0)
    assert reward_dqn == pytest.approx(0.75)


def test_run_training_episode_sends_dual_reward_dqn_to_replay():
    agent = object.__new__(FinXploreAgent)
    captured = {}

    agent.ppo_update_steps = 999
    agent._empty_ppo_buffer = lambda: {"obs": [], "actions": [], "log_probs": [], "rewards": [], "values": [], "dones": []}
    agent._sample_dual_action = lambda state_ppo, state_dqn: (
        DualAgentAction(ppo=np.array([1.0], dtype=np.float32), dqn=0),
        0.0,
        0.0,
    )
    agent._extract_dual_rewards = FinXploreAgent._extract_dual_rewards.__get__(agent, FinXploreAgent)
    agent._append_ppo_transition = FinXploreAgent._append_ppo_transition.__get__(agent, FinXploreAgent)
    agent._maybe_update_ppo = lambda ppo_buffer, next_state_ppo, done: ppo_buffer
    agent._record_training_step = lambda info, reward_ppo, reward_dqn: {"reward_ppo": reward_ppo, "reward_dqn": reward_dqn}

    def fake_store_dqn_transition(state, action, reward, next_state, done):
        captured["reward"] = reward

    agent.store_dqn_transition = fake_store_dqn_transition

    class OneStepEnv:
        def reset(self):
            return (np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32)), {}

        def step(self, action):
            next_obs = (np.array([3.0], dtype=np.float32), np.array([4.0], dtype=np.float32))
            info = {"dual_rewards": {"ppo": 10.0, "dqn": -7.0}, "reward_dqn": 99.0, "delta_sr": 88.0}
            return next_obs, 10.0, True, False, info

    agent.env = OneStepEnv()

    results = agent._run_training_episode()

    assert captured["reward"] == pytest.approx(-7.0)
    assert results[0]["reward_ppo"] == pytest.approx(10.0)
    assert results[0]["reward_dqn"] == pytest.approx(-7.0)
