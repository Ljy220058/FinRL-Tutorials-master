import numpy as np
import pandas as pd
import pytest

from finxplore.agents import FinXploreAgent
from finxplore.environment import DualAgentAction, DualUniverseDataset, FinXploreEnv


def _build_frame(dates, tickers):
    rows = []
    for tic_idx, tic in enumerate(tickers):
        base = 100.0 + tic_idx * 10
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


def _add_structured_llm_columns(df):
    frame = df.copy()
    frame["llm_sentiment"] = 4
    frame["news_impact_score"] = 0.25
    frame["confidence"] = 0.7
    frame["ticker_relevance"] = 0.8
    frame["no_news_mask"] = 0
    return frame


def _build_config():
    return {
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
        "llm": {"enabled": False},
    }


def _build_structured_llm_config():
    config = _build_config()
    config["llm"] = {
        "enabled": True,
        "sentiment_col": "llm_sentiment",
        "include_sentiment_in_state": True,
        "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"],
        "dqn_reward_eta": 0.0,
    }
    return config


def _build_dynamic_kappa_config():
    config = _build_structured_llm_config()
    config["interaction"].update(
        {
            "kappa_mode": "evidence_conditioned",
            "kappa_min": 0.0,
            "kappa_max": 0.15,
            "kappa_alpha": 3.0,
            "kappa_beta": 1.0,
            "kappa_gamma": 2.0,
        }
    )
    return config


def _build_env():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_build_frame(dates, ["AAA", "BBB"]),
        extended_df=_build_frame(dates, ["CCC"]),
    )
    return FinXploreEnv(dataset, _build_config())


def _build_env_with_existing_cap(max_existing_weight):
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_build_frame(dates, ["AAA", "BBB", "CCC"]),
        extended_df=_build_frame(dates, ["DDD"]),
    )
    config = _build_config()
    config["env"]["max_existing_weight"] = max_existing_weight
    return FinXploreEnv(dataset, config)


class _FakeDQNActionSpace:
    def __init__(self, sample_value=1):
        self.sample_value = sample_value
        self.sample_calls = 0

    def sample(self):
        self.sample_calls += 1
        return self.sample_value


class _FakeDQNAgent:
    def __init__(self, sample_value=1):
        self.action_space = _FakeDQNActionSpace(sample_value=sample_value)
        self.predict_calls = 0
        self.q_net_calls = 0
        self.exploration_rate = 0.0
        self.device = "cpu"

    def predict(self, state_dqn, deterministic=False):
        self.predict_calls += 1
        return 0, None

    def q_net(self, obs_tensor):
        self.q_net_calls += 1
        raise AssertionError("q_net should not be called")


class _FakePolicyEnv:
    def __init__(self, sample_value=1):
        self.action_space_dqn = _FakeDQNActionSpace(sample_value=sample_value)

    def get_extended_llm_prior(self):
        return np.zeros(2, dtype=np.float32)


def _build_fake_agent(policy_mode="trained", sample_value=1):
    agent = FinXploreAgent.__new__(FinXploreAgent)
    agent.config = {"interaction": {"dqn_policy_mode": policy_mode}, "system": {"seed": 7}}
    agent.env = _FakePolicyEnv(sample_value=sample_value)
    agent.agent_dqn = _FakeDQNAgent(sample_value=sample_value)
    agent.llm_enabled = False
    agent.llm_dqn_q_bias_beta = 0.0
    agent.dqn_policy_mode = policy_mode
    agent._dqn_policy_rng = np.random.default_rng(7)
    return agent


def test_default_dqn_policy_mode_uses_trained_predict_path():
    agent = _build_fake_agent()

    action = agent._select_dqn_action(np.array([0.1, 0.2], dtype=np.float32), deterministic=True)

    assert action == 0
    assert agent.agent_dqn.predict_calls == 1
    assert agent.agent_dqn.action_space.sample_calls == 0
    assert agent._last_dqn_policy_audit == {
        "dqn_policy_mode": "trained",
        "dqn_policy_action_source": "trained_q_values",
    }


def test_random_dqn_policy_mode_samples_action_space_without_dqn_predict_or_q_net():
    agent = _build_fake_agent(policy_mode="random", sample_value=1)

    action = agent._select_dqn_action(np.array([0.1, 0.2], dtype=np.float32), deterministic=True)

    assert action == 1
    assert agent.agent_dqn.predict_calls == 0
    assert agent.agent_dqn.q_net_calls == 0
    assert agent.agent_dqn.action_space.sample_calls == 1
    assert agent._last_dqn_policy_audit == {
        "dqn_policy_mode": "random",
        "dqn_policy_action_source": "random_action_space",
    }


def test_unknown_dqn_policy_mode_raises_value_error():
    agent = _build_fake_agent(policy_mode="unsupported")

    with pytest.raises(ValueError, match="dqn_policy_mode"):
        agent._select_dqn_action(np.array([0.1, 0.2], dtype=np.float32), deterministic=True)


def test_disabled_dqn_policy_mode_marks_step_result_and_zeroes_candidate_weight():
    env = _build_env()
    env.dqn_policy_mode = "disabled"
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)

    _, _, _, _, info = env.step(DualAgentAction(ppo=action_ppo, dqn=0))

    assert info["dqn_policy_mode"] == "disabled"
    assert info["dqn_policy_action_source"] == "disabled_no_candidate"
    assert info["dqn_disabled"] is True
    assert info["candidate_disabled"] is True
    assert info["accept"] is False
    assert info["reward_dqn"] == pytest.approx(0.0)
    assert info["dqn_reward_scaled"] == pytest.approx(0.0)
    assert info["extended_weight_after_sizing"] == pytest.approx(0.0)
    assert info["portfolio_weight_CCC"] == pytest.approx(0.0)


def test_build_step_result_persists_dqn_policy_audit_fields():
    agent = _build_fake_agent()
    info = {
        "date": "2021-01-01",
        "portfolio_return": 0.01,
        "reward_dqn": 0.2,
        "delta_sr": 0.3,
        "accept": True,
        "selected_sentiment": 4.0,
        "selected_asset": "CCC",
        "dqn_policy_mode": "trained",
        "dqn_policy_action_source": "trained_q_values",
        "dqn_disabled": False,
        "candidate_disabled": False,
    }

    result = agent._build_step_result(info, reward_ppo=0.4, reward_dqn=0.2)

    assert result["dqn_policy_mode"] == "trained"
    assert result["dqn_policy_action_source"] == "trained_q_values"
    assert result["dqn_disabled"] is False
    assert result["candidate_disabled"] is False


def test_dual_agent_action_step_matches_legacy_call():
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)

    env_new = _build_env()
    env_old = _build_env()
    new_obs, new_reward, new_done, new_truncated, new_info = env_new.step(DualAgentAction(ppo=action_ppo, dqn=0))
    old_obs, old_reward, old_done, old_truncated, old_info = env_old.step(action_ppo, 0)

    assert np.allclose(new_obs[0], old_obs[0])
    assert np.allclose(new_obs[1], old_obs[1])
    assert new_reward == pytest.approx(old_reward)
    assert new_done == old_done
    assert new_truncated == old_truncated
    assert new_info["selected_asset"] == old_info["selected_asset"]
    assert new_info["delta_sr"] == pytest.approx(old_info["delta_sr"])


def test_step_requires_both_ppo_and_dqn_actions():
    env = _build_env()
    with pytest.raises(ValueError, match="DualAgentAction"):
        env.step(np.array([0.25, 0.75], dtype=np.float32))


def test_step_info_contains_explicit_dual_rewards():
    env = _build_env()
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)

    _, reward_ppo, _, _, info = env.step(DualAgentAction(ppo=action_ppo, dqn=0))

    assert "dual_rewards" in info
    assert set(info["dual_rewards"]) == {"ppo", "dqn"}
    assert info["dual_rewards"]["ppo"] == pytest.approx(reward_ppo)
    assert info["dual_rewards"]["dqn"] == pytest.approx(info["reward_dqn"])


def test_step_info_contains_weight_diagnostics():
    env = _build_env()
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)

    _, _, _, _, info = env.step(DualAgentAction(ppo=action_ppo, dqn=0))

    assert info["ppo_existing_weight_sum"] == pytest.approx(1.0)
    assert info["portfolio_weight_sum"] == pytest.approx(1.0)
    assert info["kappa_mode"] == "fixed"
    assert info["kappa_value"] == pytest.approx(0.1)
    assert info["ppo_kappa"] == pytest.approx(0.1)
    assert info["extended_weight_after_sizing"] == pytest.approx(info["portfolio_weight_CCC"])
    assert set(["ppo_weight_AAA", "ppo_weight_BBB"]).issubset(info)
    assert set(["portfolio_weight_AAA", "portfolio_weight_BBB", "portfolio_weight_CCC"]).issubset(info)


def test_invalid_kappa_mode_is_rejected():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_build_frame(dates, ["AAA", "BBB"]),
        extended_df=_build_frame(dates, ["CCC"]),
    )
    config = _build_config()
    config["interaction"]["kappa_mode"] = "unsupported"

    with pytest.raises(ValueError, match="kappa_mode"):
        FinXploreEnv(dataset, config)


def test_fixed_kappa_mode_preserves_old_parsed_kappa_behavior():
    env = _build_env()
    evidence = {
        "selected_news_impact_score": 1.0,
        "selected_confidence": 1.0,
        "selected_ticker_relevance": 1.0,
        "selected_no_news_mask": 0.0,
        "selected_evidence_quality": 1.0,
        "selected_effective_score": 1.0,
    }

    assert env._resolve_kappa_value(0.1, evidence) == pytest.approx(0.1)


def test_evidence_conditioned_kappa_uses_selected_event_quality():
    dates = pd.bdate_range("2021-01-01", periods=15)
    existing_df = _add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"]))
    extended_df = _add_structured_llm_columns(_build_frame(dates, ["CCC"]))
    obs_t_date = dates[4].strftime("%Y-%m-%d")
    extended_df.loc[
        (extended_df["date"] == obs_t_date) & (extended_df["tic"] == "CCC"),
        ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"],
    ] = [0.5, 0.8, 0.5, 0.0]
    config = _build_dynamic_kappa_config()
    env = FinXploreEnv(DualUniverseDataset(existing_df=existing_df, extended_df=extended_df), config)

    _, _, _, _, info = env.step(DualAgentAction(ppo=np.array([0.25, 0.75], dtype=np.float32), dqn=0))

    evidence_quality = 0.8 * 0.5
    effective_score = 0.5 * evidence_quality
    expected_kappa = 0.15 / (1.0 + np.exp(-(3.0 * effective_score + evidence_quality)))
    assert info["kappa_mode"] == "evidence_conditioned"
    assert info["selected_news_impact_score"] == pytest.approx(0.5)
    assert info["selected_evidence_quality"] == pytest.approx(evidence_quality)
    assert info["selected_effective_score"] == pytest.approx(effective_score)
    assert info["selected_confidence"] == pytest.approx(0.8)
    assert info["selected_ticker_relevance"] == pytest.approx(0.5)
    assert info["selected_no_news_mask"] == pytest.approx(0.0)
    assert info["kappa_value"] == pytest.approx(expected_kappa)
    assert info["ppo_kappa"] == pytest.approx(expected_kappa)
    assert info["extended_weight_after_sizing"] == pytest.approx(info["portfolio_weight_CCC"])


def test_no_news_evidence_lowers_dynamic_kappa():
    env = _build_env()
    env.kappa_mode = "evidence_conditioned"
    env.kappa_min = 0.0
    env.kappa_max = 0.15
    high_quality = {
        "selected_confidence": 1.0,
        "selected_ticker_relevance": 1.0,
        "selected_no_news_mask": 0.0,
        "selected_evidence_quality": 1.0,
        "selected_effective_score": 1.0,
    }
    no_news = {
        "selected_confidence": 1.0,
        "selected_ticker_relevance": 1.0,
        "selected_no_news_mask": 1.0,
        "selected_evidence_quality": 0.0,
        "selected_effective_score": 0.0,
    }

    assert env._resolve_kappa_value(0.1, no_news) < env._resolve_kappa_value(0.1, high_quality)


def test_existing_weight_cap_disabled_preserves_parsed_weights():
    env = _build_env()
    weights, _ = env._parse_ppo_action(np.array([0.25, 0.75], dtype=np.float32))

    capped, diagnostics = env._apply_existing_weight_cap(weights)

    assert np.allclose(capped, weights)
    assert diagnostics["existing_weight_cap_enabled"] is False
    assert diagnostics["existing_weight_cap_active"] is False
    assert diagnostics["max_existing_weight_before_cap"] == pytest.approx(float(weights.max()))
    assert diagnostics["max_existing_weight_after_cap"] == pytest.approx(float(weights.max()))


def test_existing_weight_cap_uses_water_filling_redistribution():
    env = _build_env_with_existing_cap(max_existing_weight=0.5)

    capped, diagnostics = env._apply_existing_weight_cap(np.array([0.9, 0.05, 0.05], dtype=np.float32))

    assert np.allclose(capped, [0.5, 0.25, 0.25])
    assert capped.sum() == pytest.approx(1.0)
    assert capped.max() <= 0.5 + 1e-8
    assert diagnostics["existing_weight_cap_enabled"] is True
    assert diagnostics["existing_weight_cap_value"] == pytest.approx(0.5)
    assert diagnostics["existing_weight_cap_active"] is True
    assert diagnostics["max_existing_weight_before_cap"] == pytest.approx(0.9)
    assert diagnostics["max_existing_weight_after_cap"] == pytest.approx(0.5)


def test_existing_weight_cap_rejects_infeasible_cap():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_build_frame(dates, ["AAA", "BBB", "CCC"]),
        extended_df=_build_frame(dates, ["DDD"]),
    )
    config = _build_config()
    config["env"]["max_existing_weight"] = 0.2

    with pytest.raises(ValueError, match="max_existing_weight"):
        FinXploreEnv(dataset, config)


def test_step_info_contains_existing_weight_cap_diagnostics():
    env = _build_env_with_existing_cap(max_existing_weight=0.5)

    _, _, _, _, info = env.step(DualAgentAction(ppo=np.array([5.0, 0.0, 0.0], dtype=np.float32), dqn=0))

    assert info["existing_weight_cap_enabled"] is True
    assert info["existing_weight_cap_value"] == pytest.approx(0.5)
    assert info["existing_weight_cap_active"] is True
    assert info["max_existing_weight_after_cap"] <= 0.5 + 1e-8
    assert info["ppo_existing_weight_sum"] == pytest.approx(1.0)


def test_step_result_preserves_weight_diagnostics():
    agent = object.__new__(FinXploreAgent)
    info = {
        "date": "2021-01-01",
        "portfolio_return": 0.01,
        "delta_sr": 0.2,
        "accept": True,
        "selected_asset": "CCC",
        "ppo_kappa": 0.1,
        "ppo_weight_AAA": 0.4,
        "portfolio_weight_CCC": 0.1,
        "portfolio_weight_sum": 1.0,
        "existing_weight_cap_enabled": True,
        "existing_weight_cap_value": 0.5,
        "max_existing_weight_before_cap": 0.8,
        "max_existing_weight_after_cap": 0.5,
        "existing_weight_cap_active": True,
    }

    result = agent._build_step_result(info, reward_ppo=0.3, reward_dqn=0.2)

    assert result["ppo_kappa"] == pytest.approx(0.1)
    assert result["ppo_weight_AAA"] == pytest.approx(0.4)
    assert result["portfolio_weight_CCC"] == pytest.approx(0.1)
    assert result["portfolio_weight_sum"] == pytest.approx(1.0)
    assert result["existing_weight_cap_enabled"] is True
    assert result["existing_weight_cap_value"] == pytest.approx(0.5)
    assert result["max_existing_weight_before_cap"] == pytest.approx(0.8)
    assert result["max_existing_weight_after_cap"] == pytest.approx(0.5)
    assert result["existing_weight_cap_active"] is True


def test_step_dates_label_realized_return_without_future_shift():
    env = _build_env()
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)
    step_t = env.t

    _, _, _, _, info = env.step(DualAgentAction(ppo=action_ppo, dqn=0))

    assert info["decision_date"] == env.dataset.dates[step_t - 1]
    assert info["return_date"] == env.dataset.dates[step_t]
    assert info["date"] == info["return_date"]
    assert info["next_state_date"] == env.dataset.dates[step_t + 1]


def test_structured_llm_state_columns_enter_observations_once():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"])),
        extended_df=_add_structured_llm_columns(_build_frame(dates, ["CCC"])),
    )
    config = _build_structured_llm_config()
    config["llm"]["include_existing_state"] = True
    config["llm"]["include_extended_state"] = True
    env = FinXploreEnv(dataset, config)

    obs, _ = env.reset()
    obs_ppo, obs_dqn = obs

    assert env.feature_cols == ["close", "macd", "pct_change"]
    assert obs_ppo.shape == (14,)
    assert obs_dqn.shape == (19,)
    assert np.allclose(obs_ppo[-8:], [0.25, 0.7, 0.8, 0.0, 0.25, 0.7, 0.8, 0.0])
    assert np.allclose(obs_dqn[-4:], [0.25, 0.7, 0.8, 0.0])


def test_coverage_pattern_columns_do_not_leak_into_market_features():
    dates = pd.bdate_range("2021-01-01", periods=15)
    existing_df = _add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"]))
    extended_df = _add_structured_llm_columns(_build_frame(dates, ["CCC"]))
    for frame in (existing_df, extended_df):
        frame["days_since_last_news"] = 2
        frame["confidence_bin"] = 1
        frame["relevance_bin"] = 1
        frame["days_since_last_news_bin"] = 1
    config = _build_structured_llm_config()
    config["llm"]["state_cols"] = ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"]
    env = FinXploreEnv(DualUniverseDataset(existing_df=existing_df, extended_df=extended_df), config)

    assert env.feature_cols == ["close", "macd", "pct_change"]


def test_structured_llm_can_enter_extended_state_only():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"])),
        extended_df=_add_structured_llm_columns(_build_frame(dates, ["CCC"])),
    )
    config = _build_structured_llm_config()
    config["llm"]["include_existing_state"] = False
    config["llm"]["include_extended_state"] = True
    env = FinXploreEnv(dataset, config)

    obs, _ = env.reset()
    obs_ppo, obs_dqn = obs

    assert obs_ppo.shape == (6,)
    assert obs_dqn.shape == (11,)
    assert np.allclose(obs_dqn[-4:], [0.25, 0.7, 0.8, 0.0])


def test_disabled_ppo_modulation_leaves_existing_weights_unchanged():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"])),
        extended_df=_add_structured_llm_columns(_build_frame(dates, ["CCC"])),
    )
    config = _build_structured_llm_config()
    config["llm"]["enable_ppo_modulation"] = False
    env = FinXploreEnv(dataset, config)

    weights = np.array([0.25, 0.75], dtype=np.float32)
    adjusted, scaled_action, modulation = env._apply_llm_weight_modulation(weights, np.array([5.0, 1.0], dtype=np.float32))

    assert np.allclose(adjusted, weights)
    assert np.allclose(scaled_action, weights * env.hmax)
    assert np.allclose(modulation, np.ones_like(weights))


def test_gated_llm_prior_uses_score_only_when_news_confidence_and_relevance_pass():
    dates = pd.bdate_range("2021-01-01", periods=15)
    existing_df = _add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"]))
    extended_df = _add_structured_llm_columns(_build_frame(dates, ["CCC", "DDD", "EEE"]))
    obs_t_date = dates[4].strftime("%Y-%m-%d")
    extended_df.loc[(extended_df["date"] == obs_t_date) & (extended_df["tic"] == "CCC"), ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"]] = [0.6, 0.8, 0.9, 0]
    extended_df.loc[(extended_df["date"] == obs_t_date) & (extended_df["tic"] == "DDD"), ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"]] = [0.7, 0.2, 0.9, 0]
    extended_df.loc[(extended_df["date"] == obs_t_date) & (extended_df["tic"] == "EEE"), ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"]] = [0.8, 0.9, 0.9, 1]
    config = _build_structured_llm_config()
    config["llm"].update({"dqn_prior_min_confidence": 0.4, "dqn_prior_min_relevance": 0.5})
    env = FinXploreEnv(DualUniverseDataset(existing_df=existing_df, extended_df=extended_df), config)

    prior = env.get_extended_llm_prior()

    assert np.allclose(prior, [0.6, 0.0, 0.0])


def test_step_info_contains_llm_prior_diagnostics():
    dates = pd.bdate_range("2021-01-01", periods=15)
    dataset = DualUniverseDataset(
        existing_df=_add_structured_llm_columns(_build_frame(dates, ["AAA", "BBB"])),
        extended_df=_add_structured_llm_columns(_build_frame(dates, ["CCC"])),
    )
    config = _build_structured_llm_config()
    config["llm"].update({"dqn_prior_min_confidence": 0.4, "dqn_prior_min_relevance": 0.5})
    env = FinXploreEnv(dataset, config)

    _, _, _, _, info = env.step(DualAgentAction(ppo=np.array([0.25, 0.75], dtype=np.float32), dqn=0))

    assert info["llm_prior_selected"] == pytest.approx(0.25)
    assert info["llm_prior_max_asset"] == "CCC"
    assert info["llm_prior_max_value"] == pytest.approx(0.25)
    assert info["llm_gate_pass_count"] == 1


def _risk_gate_env(mode: str, **params):
    env = _build_env()
    gate = {"mode": mode, "threshold": 0.0}
    gate.update(params)
    env.accept_gate_cfg = gate
    env.accept_gate_mode = mode
    env.accept_gate_threshold = float(gate.get("threshold", 0.0))
    env.accept_gate_lambda_volatility = float(gate.get("lambda_volatility", 0.0))
    env.accept_gate_lambda_turnover = float(gate.get("lambda_turnover", 0.0))
    env.accept_gate_lambda_drawdown = float(gate.get("lambda_drawdown", 0.0))
    env.accept_gate_lambda_uncertainty = float(gate.get("lambda_uncertainty", 0.0))
    return env


def _risk_gate_inputs():
    hist_existing = np.array(
        [
            [0.010, 0.000],
            [0.015, 0.000],
            [0.005, 0.000],
            [0.020, 0.000],
            [0.000, 0.000],
        ],
        dtype=np.float32,
    )
    hist_extended = np.array([[0.50], [-0.50], [0.50], [-0.50], [0.50]], dtype=np.float32)
    w_existing = np.array([1.0, 0.0], dtype=np.float32)
    return hist_existing, hist_extended, w_existing


def test_missing_accept_gate_keeps_delta_sharpe_acceptance_rule():
    env = _build_env()
    action_ppo = np.array([0.25, 0.75], dtype=np.float32)

    _, _, _, _, info = env.step(DualAgentAction(ppo=action_ppo, dqn=0))

    assert info["accept_gate_mode"] == "delta_sharpe"
    assert info["accept"] == (info["delta_sr"] > 0)
    assert info["accept_without_gate"] == (info["delta_sr"] > 0)
    assert info["accept_score"] == pytest.approx(info["delta_sr"])


def test_risk_volatility_gate_penalizes_higher_marginal_volatility():
    env = _risk_gate_env("risk_volatility", lambda_volatility=0.02)
    hist_existing, hist_extended, w_existing = _risk_gate_inputs()

    accept, diagnostics = env._compute_accept_decision(0.5, hist_existing, hist_extended, w_existing, 0, 0.1, {})

    assert diagnostics["marginal_volatility_penalty"] > 0
    assert diagnostics["accept_score"] < 0.5
    assert accept == (diagnostics["accept_score"] > 0)


def test_risk_volatility_turnover_gate_penalizes_extra_turnover():
    env = _risk_gate_env("risk_volatility_turnover", lambda_turnover=0.005)
    hist_existing, hist_extended, w_existing = _risk_gate_inputs()
    env.last_w = env._build_current_weight(w_existing, 0, False, 0.1)

    _, diagnostics = env._compute_accept_decision(0.5, hist_existing, hist_extended, w_existing, 0, 0.1, {})

    assert diagnostics["marginal_turnover_penalty"] > 0
    assert diagnostics["accept_score"] < 0.5


def test_risk_full_gate_penalizes_worse_marginal_drawdown():
    env = _risk_gate_env("risk_full", lambda_drawdown=0.02)
    hist_existing = np.array([[0.01, 0.0], [0.01, 0.0], [0.01, 0.0], [0.01, 0.0], [0.01, 0.0]], dtype=np.float32)
    hist_extended = np.array([[0.0], [-0.30], [0.0], [0.0], [0.0]], dtype=np.float32)
    w_existing = np.array([1.0, 0.0], dtype=np.float32)

    _, diagnostics = env._compute_accept_decision(0.5, hist_existing, hist_extended, w_existing, 0, 0.1, {})

    assert diagnostics["marginal_drawdown_penalty"] > 0
    assert diagnostics["accept_score"] < 0.5


def test_evidence_conditioned_risk_gate_penalizes_missing_or_low_quality_news():
    env = _risk_gate_env("evidence_conditioned_risk", lambda_uncertainty=0.01)
    hist_existing, hist_extended, w_existing = _risk_gate_inputs()
    evidence = {"selected_confidence": 0.2, "selected_ticker_relevance": 0.3, "selected_no_news_mask": 1.0}

    _, diagnostics = env._compute_accept_decision(0.5, hist_existing, hist_extended, w_existing, 0, 0.1, evidence)

    assert diagnostics["evidence_quality"] == pytest.approx(0.0)
    assert diagnostics["uncertainty_penalty"] == pytest.approx(1.0)
    assert diagnostics["accept_score"] == pytest.approx(0.49)


def test_agent_step_result_preserves_accept_gate_diagnostics():
    agent = FinXploreAgent.__new__(FinXploreAgent)
    info = {
        "portfolio_return": 0.01,
        "delta_sr": 0.02,
        "accept": True,
        "selected_asset": "CCC",
        "accept_score": 0.018,
        "accept_gate_mode": "risk_full",
        "accept_without_gate": True,
        "marginal_volatility_penalty": 0.1,
        "marginal_turnover_penalty": 0.2,
        "marginal_drawdown_penalty": 0.3,
        "evidence_quality": 0.4,
        "uncertainty_penalty": 0.6,
        "kappa_mode": "evidence_conditioned",
        "kappa_value": 0.109,
        "selected_news_impact_score": 0.3,
        "selected_confidence": 0.7,
        "selected_ticker_relevance": 0.8,
        "selected_no_news_mask": 0.0,
        "selected_evidence_quality": 0.56,
        "selected_effective_score": 0.168,
        "extended_weight_after_sizing": 0.109,
    }

    result = agent._build_step_result(info, reward_ppo=1.0, reward_dqn=2.0)

    for key in (
        "accept_score",
        "accept_gate_mode",
        "accept_without_gate",
        "marginal_volatility_penalty",
        "marginal_turnover_penalty",
        "marginal_drawdown_penalty",
        "evidence_quality",
        "uncertainty_penalty",
        "kappa_mode",
        "kappa_value",
        "selected_news_impact_score",
        "selected_confidence",
        "selected_ticker_relevance",
        "selected_no_news_mask",
        "selected_evidence_quality",
        "selected_effective_score",
        "extended_weight_after_sizing",
    ):
        assert result[key] == info[key]
