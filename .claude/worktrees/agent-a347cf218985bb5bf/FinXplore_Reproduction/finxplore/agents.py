"""FinXplore 的 PPO + DQN 双智能体编排。

PPO 学习已有资产的组合权重，DQN 学习从扩展资产池中选择候选资产。
本文件负责把 stable-baselines3 的模型接到自定义环境交互循环中。

为什么这里不是直接调用 PPO.learn()/DQN.learn()：
FinXplore 的环境一步需要两个动作：PPO 连续动作 + DQN 离散动作。
标准 SB3 单智能体 learn 接口不直接支持这种协同交互，因此这里手写训练循环，
同时手动更新 PPO buffer 和 DQN replay buffer。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.logger import configure
from tqdm import tqdm

from .encoders import CoverageAwareCandidateEventEncoder, CoverageFiLMCandidateEventEncoder, ParameterMatchedMLPEventEncoder
from .environment import DualAgentAction


class DQNPolicyEnvAdapter(gym.Env):
    """给 DQN 模型占位用的最小环境适配器。

    实际交互发生在 FinXploreEnv.step(DualAgentAction(...)) 中。
    这里的适配器只是为了让 stable-baselines3 DQN 拿到合法的状态/动作空间。
    这样可以把“策略网络容器”和“真实双智能体环境”明确区分，更适合论文 artifact 审查。
    """

    def __init__(self, action_space, observation_space):
        self.action_space = action_space
        self.observation_space = observation_space

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {}


def resolve_device(config: dict[str, Any]) -> str:
    """根据配置选择 CPU/CUDA；auto 会在有 GPU 时自动使用 CUDA。"""
    device = config["system"].get("device", "auto")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class FinXploreAgent:
    """封装 PPO/DQN 的构建、训练、评估和环境切换。

    学习时可以把它看成“双智能体控制器”：
    - ``agent_ppo``：负责连续控制，即 existing 资产权重。
    - ``agent_dqn``：负责离散选择，即 extended 候选资产编号。
    - ``env``：负责把两个动作合成一次组合调整并返回奖励。
    """

    def __init__(self, config: dict[str, Any], env):
        self.config = config
        self.env = env
        llm_cfg = config.get("llm", {})
        # LLM 扩展只影响 DQN 动作选择偏置
        self.llm_enabled = bool(llm_cfg.get("enabled", False))
        self.llm_dqn_q_bias_beta = float(llm_cfg.get("dqn_q_bias_beta", 0.0))
        device = resolve_device(config)
        self.agent_ppo = self._build_ppo_agent(device)
        self.agent_dqn = self._build_dqn_agent(device)
        self.agent_dqn.set_logger(configure(folder=None, format_strings=[]))
        interaction_cfg = config.get("interaction", {}) or {}
        self.dqn_policy_mode = str(interaction_cfg.get("dqn_policy_mode", "trained"))
        self._validate_dqn_policy_mode()
        self._dqn_policy_rng = np.random.default_rng(int(config["system"]["seed"]))
        self._set_dqn_policy_audit(self.dqn_policy_mode, "trained_q_values")
        if hasattr(self.env, "dqn_policy_mode"):
            self.env.dqn_policy_mode = self.dqn_policy_mode
        self._load_ppo_training_hyperparams()

    def _build_ppo_agent(self, device: str) -> PPO:
        """构建 PPO：输入已有资产状态，输出连续权重动作。

        ``MlpPolicy`` 说明这里使用全连接神经网络处理展平后的状态向量。
        ``net_arch`` 分别给策略网络和值函数网络设置隐藏层。
        """
        cfg = self.config["agent1"]
        # PPO 策略网络隐藏层
        net_arch = list(cfg.get("net_arch", [256, 256]))
        policy_kwargs = dict(net_arch=dict(pi=net_arch, vf=net_arch))
        policy_kwargs.update(self._encoder_policy_kwargs("ppo"))
        return PPO(
            "MlpPolicy",
            self.env,
            verbose=1,# 打印训练进度
            learning_rate=cfg["learning_rate"],
            n_steps=cfg["n_steps"],
            batch_size=cfg["batch_size"],
            gamma=cfg["gamma"],
            ent_coef=cfg.get("ent_coef", 0.01),
            clip_range=cfg["clip_range"],
            policy_kwargs=policy_kwargs,
            seed=self.config["system"]["seed"],
            device=device,
        )

    def _build_dqn_env(self, env) -> DQNPolicyEnvAdapter:
        """根据当前 FinXplore 环境创建 DQN 需要的占位环境。"""
        return DQNPolicyEnvAdapter(env.action_space_dqn, env.observation_space_dqn)

    def _build_dqn_agent(self, device: str) -> DQN:
        """构建 DQN：输入 DQN 状态，输出扩展资产的离散编号。

        DQN 的 action space 是 ``Discrete(n_extended)``，所以输出可以理解为
        “当前最值得探索的候选资产是哪一个”。
        """
        cfg = self.config["agent2"]
        dqn_env = self._build_dqn_env(self.env)
        policy_kwargs = dict(net_arch=list(cfg.get("net_arch", [256, 256])))
        policy_kwargs.update(self._encoder_policy_kwargs("dqn"))
        return DQN(
            "MlpPolicy",
            dqn_env,
            verbose=1,
            learning_rate=cfg["learning_rate"],
            buffer_size=cfg["buffer_size"],
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            tau=cfg["tau"],
            gamma=cfg["gamma"],
            train_freq=cfg["train_freq"],
            gradient_steps=cfg["gradient_steps"],
            target_update_interval=cfg["target_update_interval"],
            exploration_fraction=cfg["exploration_fraction"],
            exploration_initial_eps=cfg["exploration_initial_eps"],
            exploration_final_eps=cfg["exploration_final_eps"],
            policy_kwargs=policy_kwargs,
            seed=self.config["system"]["seed"],
            device=device,
        )

    def _encoder_policy_kwargs(self, policy_kind: str) -> dict[str, Any]:
        """Build optional SB3 feature-extractor kwargs for PPO or DQN."""
        encoder_cfg = self.config.get("encoder", {}) or {}
        encoder_type = encoder_cfg.get("type")
        if encoder_type not in {"coverage_candidate", "coverage_reconfigurable", "coverage_film_candidate", "parameter_matched_mlp"}:
            return {}
        llm_cfg = self.config.get("llm", {}) or {}
        llm_state_cols = list(encoder_cfg.get("llm_state_cols", llm_cfg.get("state_cols", [])))
        dual_view_event_state = str(llm_cfg.get("event_view_mode", "asset_state")) == "dual_view"
        if policy_kind == "ppo":
            if dual_view_event_state:
                # PPO receives a compact portfolio-level event summary, not an
                # asset x state matrix. Keep the default extractor for this
                # branch and reserve event encoders for DQN candidate tails.
                return {}
            event_asset_count = self.env.n_existing if bool(llm_cfg.get("include_existing_state", False)) else 0
            aggregation = encoder_cfg.get("ppo_aggregation", "mean")
        elif policy_kind == "dqn":
            event_asset_count = self.env.n_extended if bool(llm_cfg.get("include_extended_state", True)) else 0
            aggregation = encoder_cfg.get("dqn_aggregation", "flatten")
        else:
            raise ValueError(f"Unsupported policy kind for encoder: {policy_kind}")
        if event_asset_count <= 0:
            return {}
        extractor_class = CoverageAwareCandidateEventEncoder
        if encoder_type == "parameter_matched_mlp":
            extractor_class = ParameterMatchedMLPEventEncoder
        elif encoder_type == "coverage_film_candidate":
            extractor_class = CoverageFiLMCandidateEventEncoder
        extractor_kwargs = {
                "llm_state_cols": llm_state_cols,
                "event_asset_count": event_asset_count,
                "event_hidden_dim": int(encoder_cfg.get("event_hidden_dim", 32)),
                "output_dim": int(encoder_cfg.get("output_dim", 256)),
                "aggregation": aggregation,
        }
        if extractor_class in {CoverageAwareCandidateEventEncoder, CoverageFiLMCandidateEventEncoder}:
            extractor_kwargs["pattern_embedding_dim"] = int(encoder_cfg.get("pattern_embedding_dim", 8))
        return {
            "features_extractor_class": extractor_class,
            "features_extractor_kwargs": extractor_kwargs,
        }

    def _load_ppo_training_hyperparams(self) -> None:
        """读取手写 PPO 更新循环需要的超参数。"""
        cfg = self.config["agent1"]
        self.ppo_gamma = float(cfg["gamma"])
        self.ppo_gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.ppo_clip_range = float(cfg["clip_range"])
        self.ppo_vf_coef = float(cfg.get("vf_coef", 0.5))
        self.ppo_update_epochs = int(cfg.get("ppo_epochs", 4))
        self.ppo_update_steps = int(cfg["n_steps"])

    def _empty_ppo_buffer(self) -> Dict[str, list]:
        """创建 PPO 轨迹缓存，用于攒够 n_steps 后更新策略。"""
        return defaultdict(list)

    def _sample_ppo_action(self, state, deterministic: bool = False):
        """从 PPO 当前策略取动作，同时记录 log_prob 和 value。

        训练阶段使用随机采样；回测阶段使用策略均值，避免 ``predict()``
        对 Box 动作的截断把连续权重压扁成近似常数。
        """
        obs_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.agent_ppo.device).unsqueeze(0)
        distribution = self.agent_ppo.policy.get_distribution(obs_tensor)
        if deterministic:
            action_tensor = distribution.distribution.mean
            log_prob = torch.zeros((), device=self.agent_ppo.device)
        else:
            action_tensor = distribution.distribution.sample()
            log_prob = distribution.log_prob(action_tensor)
        value = self.agent_ppo.policy.predict_values(obs_tensor)
        return (
            action_tensor.detach().cpu().numpy().reshape(-1),
            float(log_prob.detach().cpu().item()),
            float(value.detach().cpu().item()),
        )

    def sample_ppo_action(self, state):
        """从 PPO 当前策略中采样动作，同时记录 log_prob 和 value。"""
        return self._sample_ppo_action(state, deterministic=False)

    def get_ppo_value(self, state) -> float:
        """估计状态价值，用于 episode 未结束时计算 bootstrap value。"""
        obs_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.agent_ppo.device).unsqueeze(0)
        value = self.agent_ppo.policy.predict_values(obs_tensor)
        return float(value.detach().cpu().item())

    def compute_gae(self, rewards, values, dones, last_value):
        """计算 GAE 优势函数，让 PPO 更新更稳定。

        advantage 衡量“这个动作比当前价值函数预期好多少”。GAE 通过折扣和
        lambda 平滑多步 TD 误差，减少方差，适合 PPO 这种 on-policy 更新。
        """
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        # 从后往前计算 GAE，避免依赖未来信息
        for t in reversed(range(len(rewards))):
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            next_non_terminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.ppo_gamma * next_value * next_non_terminal - values[t]
            gae = delta + self.ppo_gamma * self.ppo_gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        return advantages, advantages + values

    def update_ppo_policy(self, ppo_buffer, last_value):
        """用缓存轨迹执行一次 PPO clipped objective 更新。

        PPO 的关键思想是：可以提高好动作的概率，但不能让新策略偏离旧策略太远。
        代码中的 ratio/clamp 就是在限制策略更新幅度，减少训练崩掉的风险。
        """
        rewards = np.asarray(ppo_buffer["rewards"], dtype=np.float32)
        values = np.asarray(ppo_buffer["values"], dtype=np.float32)
        dones = np.asarray(ppo_buffer["dones"], dtype=np.float32)
        advantages, returns = self.compute_gae(rewards, values, dones, last_value)
        obs_tensor = torch.as_tensor(np.asarray(ppo_buffer["obs"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        actions_tensor = torch.as_tensor(np.asarray(ppo_buffer["actions"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        old_log_probs_tensor = torch.as_tensor(np.asarray(ppo_buffer["log_probs"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=self.agent_ppo.device)
        advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=self.agent_ppo.device)
        # 标准化 advantage，降低不同 episode 收益尺度造成的训练震荡。
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)

        n_samples = obs_tensor.shape[0]
        batch_size = min(self.agent_ppo.batch_size, n_samples)
        for _ in range(self.ppo_update_epochs):
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                mb_idx = indices[start:end]
                mb_obs = obs_tensor[mb_idx]
                mb_actions = actions_tensor[mb_idx]
                mb_old_log_probs = old_log_probs_tensor[mb_idx]
                mb_advantages = advantages_tensor[mb_idx]
                mb_returns = returns_tensor[mb_idx]

                distribution = self.agent_ppo.policy.get_distribution(mb_obs)
                new_log_probs = distribution.log_prob(mb_actions)
                entropy = distribution.entropy().mean()
                values_pred = self.agent_ppo.policy.predict_values(mb_obs).flatten()

                ratio = torch.exp(new_log_probs - mb_old_log_probs)
                # PPO 的核心：限制新旧策略概率比，避免策略一步更新过猛。
                policy_loss_1 = mb_advantages * ratio
                policy_loss_2 = mb_advantages * torch.clamp(ratio, 1.0 - self.ppo_clip_range, 1.0 + self.ppo_clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                value_loss = F.mse_loss(values_pred, mb_returns)
                loss = policy_loss + self.ppo_vf_coef * value_loss - self.agent_ppo.ent_coef * entropy

                self.agent_ppo.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent_ppo.policy.parameters(), self.agent_ppo.max_grad_norm)
                self.agent_ppo.policy.optimizer.step()

    def store_dqn_transition(self, state, action, reward, next_state, done):
        """把 DQN 的一步交互写入 replay buffer，并按频率触发训练。

        DQN 是 off-policy 方法，可以复用过去经验；所以每一步都存入 replay buffer，
        等样本数超过 learning_starts 后再按 train_freq 周期训练。
        """
        obs = np.asarray(state, dtype=np.float32).reshape(1, -1)
        next_obs = np.asarray(next_state, dtype=np.float32).reshape(1, -1)
        actions = np.array([[int(action)]], dtype=np.int64)
        rewards = np.array([float(reward)], dtype=np.float32)
        dones = np.array([bool(done)], dtype=np.float32)
        self.agent_dqn.replay_buffer.add(obs, next_obs, actions, rewards, dones, [{}])
        self.agent_dqn.num_timesteps += 1
        self.agent_dqn._on_step()
        self._maybe_train_dqn()

    def _dqn_train_frequency(self):
        """兼容 stable-baselines3 不同版本的 train_freq 表示方式。"""
        train_freq = self.agent_dqn.train_freq
        return train_freq.frequency if hasattr(train_freq, "frequency") else int(train_freq)

    def _maybe_train_dqn(self):
        """DQN 达到 learning_starts 且满足 train_freq 后才更新。"""
        if self.agent_dqn.num_timesteps <= self.agent_dqn.learning_starts:
            return
        train_frequency = self._dqn_train_frequency()
        if self.agent_dqn.num_timesteps % train_frequency != 0:
            return
        gradient_steps = self.agent_dqn.gradient_steps or train_frequency
        self.agent_dqn.train(batch_size=self.agent_dqn.batch_size, gradient_steps=gradient_steps)

    def _extract_dual_rewards(self, info, reward_ppo):
        """Read explicit PPO/DQN rewards from env info, with legacy fallback."""
        dual_rewards = info.get("dual_rewards", {})
        ppo_reward = float(dual_rewards.get("ppo", reward_ppo))
        dqn_reward = float(dual_rewards.get("dqn", info.get("reward_dqn", info.get("delta_sr", 0.0))))
        return ppo_reward, dqn_reward

    def _build_step_result(self, info, reward_ppo, reward_dqn):
        """把环境返回信息整理成后续评估需要的一行记录。"""
        result = {
            "date": info.get("date"),
            "portfolio_return": float(info.get("portfolio_return", 0.0)),
            "reward_ppo": float(reward_ppo),
            "reward_dqn": float(reward_dqn),
            "delta_sr": float(info.get("delta_sr", reward_dqn)),
            "accept": bool(info.get("accept", False)),
            "selected_sentiment": float(info.get("selected_sentiment", 3.0)),
            "selected_asset": info.get("selected_asset"),
        }
        for key in ("decision_date", "return_date", "next_state_date"):
            if key in info:
                result[key] = info[key]
        for key in ("llm_prior_selected", "llm_prior_max_asset", "llm_prior_max_value", "llm_gate_pass_count"):
            if key in info:
                result[key] = info[key]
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
            "selected_effective_score",
            "portfolio_event_exposure",
            "news_coverage_density",
            "average_evidence_quality",
            "event_dispersion",
            "selected_effective_news_impact",
            "selected_evidence_quality",
            "selected_missing_pattern_id",
            "dqn_policy_mode",
            "dqn_policy_action_source",
        ):
            if key in info:
                result[key] = info[key]
        for key, value in info.items():
            if key.startswith(("ppo_weight_", "portfolio_weight_")) or key in (
                "ppo_kappa",
                "ppo_existing_weight_sum",
                "portfolio_weight_sum",
                "existing_weight_cap_enabled",
                "existing_weight_cap_value",
                "max_existing_weight_before_cap",
                "max_existing_weight_after_cap",
                "existing_weight_cap_active",
                "extended_weight_after_sizing",
                "dqn_disabled",
                "candidate_disabled",
            ):
                result[key] = value
        return result

    def _select_dqn_action(self, state_dqn, deterministic: bool):
        """选择 DQN 动作；policy mode 可做 trained/random/disabled 贡献审计。"""
        mode = self._validate_dqn_policy_mode()
        if mode == "disabled":
            self._set_dqn_policy_audit(mode, "disabled_no_candidate")
            return 0
        if mode == "random":
            self._set_dqn_policy_audit(mode, "random_action_space")
            action_space = getattr(self.agent_dqn, "action_space", None) or self.env.action_space_dqn
            return int(action_space.sample())

        if not self.llm_enabled or self.llm_dqn_q_bias_beta == 0.0:
            action_dqn, _ = self.agent_dqn.predict(state_dqn, deterministic=deterministic)
            self._set_dqn_policy_audit(mode, "trained_q_values")
            return int(action_dqn)
        if (not deterministic) and (np.random.rand() < float(self.agent_dqn.exploration_rate)):
            self._set_dqn_policy_audit(mode, "trained_q_values")
            return int(self.agent_dqn.action_space.sample())
        obs_tensor = torch.as_tensor(state_dqn, dtype=torch.float32, device=self.agent_dqn.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.agent_dqn.q_net(obs_tensor).detach().cpu().numpy().reshape(-1)
        llm_prior = np.asarray(self.env.get_extended_llm_prior(), dtype=np.float32).reshape(-1)
        if llm_prior.shape[0] != q_values.shape[0]:
            # 如果 prior 维度不匹配，回退到原始 DQN，避免错误偏置动作。
            action_dqn, _ = self.agent_dqn.predict(state_dqn, deterministic=deterministic)
            self._set_dqn_policy_audit(mode, "trained_q_values")
            return int(action_dqn)
        self._set_dqn_policy_audit(mode, "trained_q_values")
        return int(np.argmax(q_values + self.llm_dqn_q_bias_beta * llm_prior))

    def _sample_dual_action(self, state_ppo, state_dqn, deterministic: bool = False):
        """Build the explicit PPO+DQN action package for one environment step."""
        action_ppo, log_prob_ppo, value_ppo = self._sample_ppo_action(state_ppo, deterministic=deterministic)
        action_dqn = self._select_dqn_action(state_dqn, deterministic=deterministic)
        if hasattr(self.env, "dqn_policy_mode"):
            self.env.dqn_policy_mode = self._last_dqn_policy_audit["dqn_policy_mode"]
            self.env.dqn_policy_action_source = self._last_dqn_policy_audit["dqn_policy_action_source"]
        return DualAgentAction(ppo=action_ppo, dqn=action_dqn), log_prob_ppo, value_ppo

    def _append_ppo_transition(
        self,
        ppo_buffer,
        state_ppo,
        action_ppo,
        log_prob_ppo,
        reward_ppo,
        value_ppo,
        done,
    ) -> None:
        """Append only PPO on-policy fields to the PPO trajectory buffer."""
        ppo_buffer["obs"].append(state_ppo)
        ppo_buffer["actions"].append(action_ppo)
        ppo_buffer["log_probs"].append(log_prob_ppo)
        ppo_buffer["rewards"].append(float(reward_ppo))
        ppo_buffer["values"].append(value_ppo)
        ppo_buffer["dones"].append(done)

    def _maybe_update_ppo(self, ppo_buffer, next_state_ppo, done):
        """Update PPO when enough on-policy samples are collected or an episode ends."""
        if len(ppo_buffer["obs"]) < self.ppo_update_steps and not done:
            return ppo_buffer
        last_value = 0.0 if done else self.get_ppo_value(next_state_ppo)
        self.update_ppo_policy(ppo_buffer, last_value)
        return self._empty_ppo_buffer()

    def _record_training_step(self, info, reward_ppo, reward_dqn):
        """Build one persisted training/evaluation row."""
        return self._build_step_result(info, reward_ppo, reward_dqn)

    def _dqn_policy_mode(self) -> str:
        """Read the DQN contribution-audit policy mode with backward-compatible default."""
        if hasattr(self, "dqn_policy_mode"):
            return str(self.dqn_policy_mode)
        return str((self.config.get("interaction", {}) or {}).get("dqn_policy_mode", "trained"))

    def _validate_dqn_policy_mode(self) -> str:
        mode = self._dqn_policy_mode()
        if mode not in {"trained", "random", "disabled"}:
            raise ValueError(f"Unsupported interaction.dqn_policy_mode={mode!r}")
        return mode

    def _set_dqn_policy_audit(self, mode: str, source: str) -> None:
        self._last_dqn_policy_audit = {
            "dqn_policy_mode": mode,
            "dqn_policy_action_source": source,
        }

    def _run_training_episode(self):
        """Run one full training episode while keeping PPO and DQN update paths separate."""
        obs, _ = self.env.reset()
        state_ppo, state_dqn = obs
        done = False
        episode_results = []
        ppo_buffer = self._empty_ppo_buffer()

        while not done:
            dual_action, log_prob_ppo, value_ppo = self._sample_dual_action(state_ppo, state_dqn)
            next_obs, reward_ppo, terminated, truncated, info = self.env.step(dual_action)
            next_state_ppo, next_state_dqn = next_obs
            reward_ppo, reward_dqn = self._extract_dual_rewards(info, reward_ppo)
            done = bool(terminated or truncated)

            self._append_ppo_transition(
                ppo_buffer,
                state_ppo,
                dual_action.ppo,
                log_prob_ppo,
                reward_ppo,
                value_ppo,
                done,
            )
            self.store_dqn_transition(state_dqn, dual_action.dqn, reward_dqn, next_state_dqn, done)
            ppo_buffer = self._maybe_update_ppo(ppo_buffer, next_state_ppo, done)
            episode_results.append(self._record_training_step(info, reward_ppo, reward_dqn))
            state_ppo, state_dqn = next_state_ppo, next_state_dqn

        return episode_results

    def bind_environment(self, env):
        """训练后切换到测试/回测环境，同时更新 PPO 和 DQN 的环境句柄。"""
        self.env = env
        if hasattr(self.env, "dqn_policy_mode"):
            self.env.dqn_policy_mode = self._validate_dqn_policy_mode()
        self.agent_ppo.set_env(env)
        self.agent_dqn.set_env(self._build_dqn_env(env))

    def evaluate(self, total_timesteps: int | None = None):
        """用确定性策略在测试/回测区间运行，不再向 replay buffer 写训练样本。

        这里对应论文/实验里的 out-of-sample evaluation：智能体不再学习，
        只用训练好的策略在测试时间段逐日做组合决策。
        """
        obs, _ = self.env.reset()
        state_ppo, state_dqn = obs
        results = []
        max_steps = total_timesteps if total_timesteps is not None else max(1, len(self.env.dataset.dates))
        for _ in tqdm(range(max_steps), desc="Evaluation", unit="step"):
            # 回测阶段也走与训练一致的动作生成入口，只切换到 deterministic=True。
            dual_action, _, _ = self._sample_dual_action(state_ppo, state_dqn, deterministic=True)
            next_obs, reward_ppo, terminated, truncated, info = self.env.step(dual_action)
            reward_ppo, reward_dqn = self._extract_dual_rewards(info, reward_ppo)
            results.append(self._build_step_result(info, reward_ppo, reward_dqn))
            state_ppo, state_dqn = next_obs
            if terminated or truncated:
                break
        return results

    def train(self, total_episodes: int):
        """训练主循环：每一步 PPO 给权重，DQN 选候选资产，环境返回两类奖励。

        一个 episode 会从训练区间 warmup 后的第一天跑到训练区间结束。
        PPO 使用本轮采集到的 on-policy 轨迹更新；DQN 同时从 replay buffer
        中抽样更新。函数最终返回最后一个 episode 的逐步结果，用于生成训练报告。
        """
        final_episode_results = []
        for episode_idx in tqdm(range(total_episodes), desc="Training Episodes", unit="ep"):
            episode_results = self._run_training_episode()
            if episode_idx == total_episodes - 1:
                final_episode_results = episode_results
        return final_episode_results
