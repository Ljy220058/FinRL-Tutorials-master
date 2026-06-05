
import torch
import numpy as np
import gymnasium as gym
import torch.nn.functional as F
from collections import deque
from typing import Dict
from tqdm import tqdm
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.logger import configure

# 用于调试的 DQN 环境，返回固定奖励
class DummyDQNEnv(gym.Env):
    def __init__(self, action_space, observation_space):
        self.action_space = action_space
        self.observation_space = observation_space
    # 重置环境，返回固定奖励
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}
    # 步进环境，返回固定奖励
    def step(self, action):
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {}


def resolve_device(config):
    device = config['system'].get('device', 'auto')
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


class FinXploreAgent:
    def __init__(self, config, env):
        self.config = config
        self.env = env
        # 初始化 LLM 相关参数

        llm_cfg = config.get("llm", {})
        self.llm_enabled = bool(llm_cfg.get("enabled", False))
        self.llm_dqn_q_bias_beta = float(llm_cfg.get("dqn_q_bias_beta", 0.0))
        
        device = resolve_device(config)
        # 初始化 PPO 策略
        self.agent_ppo = self._build_ppo_agent(device)
        self.agent_dqn = self._build_dqn_agent(device)
        self.agent_dqn.set_logger(configure(folder=None, format_strings=[]))
        self._load_ppo_training_hyperparams()

    def _build_ppo_agent(self, device):
        agent1_cfg = self.config['agent1']
        # 初始化 PPO 策略，严格对齐论文：2层256神经元
        policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
        return PPO(
            "MlpPolicy",
            self.env,
            verbose=1,
            learning_rate=agent1_cfg['learning_rate'],
            n_steps=agent1_cfg['n_steps'],
            batch_size=agent1_cfg['batch_size'],
            gamma=agent1_cfg['gamma'],
            ent_coef=agent1_cfg.get('ent_coef', 0.01),
            clip_range=agent1_cfg['clip_range'],
            policy_kwargs=policy_kwargs,
            seed=self.config['system']['seed'],
            device=device
        )

    def _build_dqn_agent(self, device):
        agent2_cfg = self.config['agent2']
        dqn_env = self._build_dqn_env(self.env)
        # 初始化 DQN 策略，严格对齐论文：2层256神经元
        policy_kwargs = dict(net_arch=[256, 256])
        return DQN(
            "MlpPolicy",
            dqn_env,
            verbose=1,
            learning_rate=agent2_cfg['learning_rate'],
            buffer_size=agent2_cfg['buffer_size'],
            learning_starts=agent2_cfg['learning_starts'],
            batch_size=agent2_cfg['batch_size'],
            tau=agent2_cfg['tau'],
            gamma=agent2_cfg['gamma'],
            train_freq=agent2_cfg['train_freq'],
            gradient_steps=agent2_cfg['gradient_steps'],
            target_update_interval=agent2_cfg['target_update_interval'],
            exploration_fraction=agent2_cfg['exploration_fraction'],
            exploration_initial_eps=agent2_cfg['exploration_initial_eps'],
            exploration_final_eps=agent2_cfg['exploration_final_eps'],
            policy_kwargs=policy_kwargs,
            seed=self.config['system']['seed'],
            device=device
        )

        # 初始化 DQN 环境，返回固定奖励
    def _build_dqn_env(self, env):
        return DummyDQNEnv(env.action_space_dqn, env.observation_space_dqn)

    def _load_ppo_training_hyperparams(self):
        agent1_cfg = self.config['agent1']
        self.ppo_gamma = float(agent1_cfg['gamma'])
        self.ppo_gae_lambda = float(agent1_cfg.get('gae_lambda', 0.95))
        self.ppo_clip_range = float(agent1_cfg['clip_range'])
        self.ppo_vf_coef = float(agent1_cfg.get('vf_coef', 0.5))
        self.ppo_update_epochs = int(agent1_cfg.get('ppo_epochs', 4))
        self.ppo_update_steps = int(agent1_cfg['n_steps'])

    def store_dqn_transition(self, state, action, reward, next_state, done):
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
        train_freq = self.agent_dqn.train_freq
        return train_freq.frequency if hasattr(train_freq, "frequency") else int(train_freq)

    def _maybe_train_dqn(self):
        if self.agent_dqn.num_timesteps <= self.agent_dqn.learning_starts:
            return
        train_frequency = self._dqn_train_frequency()
        if self.agent_dqn.num_timesteps % train_frequency != 0:
            return
        gradient_steps = self.agent_dqn.gradient_steps
        if gradient_steps <= 0:
            gradient_steps = train_frequency
        self.agent_dqn.train(batch_size=self.agent_dqn.batch_size, gradient_steps=gradient_steps)

    def sample_ppo_action(self, state):
        obs_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.agent_ppo.device).unsqueeze(0)
        distribution = self.agent_ppo.policy.get_distribution(obs_tensor)
        action_tensor = distribution.distribution.sample()
        log_prob = distribution.log_prob(action_tensor)
        value = self.agent_ppo.policy.predict_values(obs_tensor)
        return (
            action_tensor.detach().cpu().numpy().reshape(-1),
            float(log_prob.detach().cpu().item()),
            float(value.detach().cpu().item())
        )

    def get_ppo_value(self, state):
        obs_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.agent_ppo.device).unsqueeze(0)
        value = self.agent_ppo.policy.predict_values(obs_tensor)
        return float(value.detach().cpu().item())

    def compute_gae(self, rewards, values, dones, last_value):
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            # 如果是最后一个时间步，next_value 是 last_value
            if t == len(rewards) - 1:
                next_value = last_value
            else:
                next_value = values[t + 1]
            next_non_terminal = 1.0 - float(dones[t])
            # 计算 delta=r[t] + gamma * V_{t+1} * (1 - done[t+1]) - V_t
            delta = rewards[t] + self.ppo_gamma * next_value * next_non_terminal - values[t]
            # 计算 GAE=delta + gamma * lambda * next_non_terminal * gae
            gae = delta + self.ppo_gamma * self.ppo_gae_lambda * next_non_terminal * gae
            # 计算 advantages=t+1 + gamma * lambda * next_non_terminal * advantages_{t+1}
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update_ppo_policy(self, ppo_buffer, last_value):
        # 计算 advantages 和 returns
        rewards = np.asarray(ppo_buffer["rewards"], dtype=np.float32)
        values = np.asarray(ppo_buffer["values"], dtype=np.float32)
        dones = np.a*sarray(ppo_buffer["dones"], dtype=np.float32)
        advantages, returns = self.compute_gae(rewards, values, dones, last_value)
        # 转换为张量
        obs_tensor = torch.as_tensor(np.asarray(ppo_buffer["obs"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        actions_tensor = torch.as_tensor(np.asarray(ppo_buffer["actions"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        old_log_probs_tensor = torch.as_tensor(np.asarray(ppo_buffer["log_probs"], dtype=np.float32), dtype=torch.float32, device=self.agent_ppo.device)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=self.agent_ppo.device)
        advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=self.agent_ppo.device)
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)

        n_samples = obs_tensor.shape[0]
        batch_size = min(self.agent_ppo.batch_size, n_samples)
        # 更新策略网络
        for _ in range(self.ppo_update_epochs):
            # 随机打乱数据
            indices = np.random.permutation(n_samples)
            # 小批量训练
            for start in range(0, n_samples, batch_size):
                # 提取小批量数据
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
                # 计算策略损失
                policy_loss_1 = mb_advantages * ratio
                policy_loss_2 = mb_advantages * torch.clamp(ratio, 1.0 - self.ppo_clip_range, 1.0 + self.ppo_clip_range)

                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()
                value_loss = F.mse_loss(values_pred, mb_returns)
                loss = policy_loss + self.ppo_vf_coef * value_loss - self.agent_ppo.ent_coef * entropy

                self.agent_ppo.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent_ppo.policy.parameters(), self.agent_ppo.max_grad_norm)
                self.agent_ppo.policy.optimizer.step()

    def _empty_ppo_buffer(self) -> Dict[str, list]:
        return {"obs": [], "actions": [], "log_probs": [], "rewards": [], "values": [], "dones": []}

    def _append_ppo_transition(self, ppo_buffer, state_ppo, action_ppo, log_prob_ppo, reward_ppo, value_ppo, done):
        ppo_buffer["obs"].append(state_ppo)
        ppo_buffer["actions"].append(action_ppo)
        ppo_buffer["log_probs"].append(log_prob_ppo)
        ppo_buffer["rewards"].append(float(reward_ppo))
        ppo_buffer["values"].append(value_ppo)
        ppo_buffer["dones"].append(done)

    def _update_ppo_if_needed(self, ppo_buffer, done, next_state_ppo):
        should_update = len(ppo_buffer["obs"]) >= self.ppo_update_steps or done
        if not should_update:
            return ppo_buffer
        last_value = 0.0 if done else self.get_ppo_value(next_state_ppo)
        self.update_ppo_policy(ppo_buffer, last_value)
        return self._empty_ppo_buffer()

    def _build_step_result(self, info, reward_ppo, reward_dqn):
        return {
            "date": info.get("date"),
            "portfolio_return": float(info.get("portfolio_return", 0.0)),
            "reward_ppo": float(reward_ppo),
            "reward_dqn": float(reward_dqn),
            "delta_sr": float(info.get("delta_sr", reward_dqn)),
            "accept": bool(info.get("accept", False)),
            "selected_sentiment": float(info.get("selected_sentiment", 3.0)),
            "selected_asset": info.get("selected_asset")
        }

    # LLM增加：在DQN动作选择时执行 Q(a)+beta*s_a 偏置
    def _select_dqn_action(self, state_dqn, deterministic):
        if not self.llm_enabled or self.llm_dqn_q_bias_beta == 0.0:
            action_dqn, _ = self.agent_dqn.predict(state_dqn, deterministic=deterministic)
            return int(action_dqn)
        if (not deterministic) and (np.random.rand() < float(self.agent_dqn.exploration_rate)):
            return int(self.agent_dqn.action_space.sample())
        obs_tensor = torch.as_tensor(state_dqn, dtype=torch.float32, device=self.agent_dqn.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.agent_dqn.q_net(obs_tensor).detach().cpu().numpy().reshape(-1)
        sentiment_prior = np.asarray(self.env.get_extended_sentiment_prior(), dtype=np.float32).reshape(-1)
        if sentiment_prior.shape[0] != q_values.shape[0]:
            action_dqn, _ = self.agent_dqn.predict(state_dqn, deterministic=deterministic)
            return int(action_dqn)
        final_scores = q_values + self.llm_dqn_q_bias_beta * sentiment_prior
        return int(np.argmax(final_scores))

    def bind_environment(self, env):
        self.env = env
        self.agent_ppo.set_env(env)
        self.agent_dqn.set_env(self._build_dqn_env(env))

    def evaluate(self, total_timesteps=None):
        obs, _ = self.env.reset()
        state_ppo, state_dqn = obs
        results = []
        max_steps = total_timesteps if total_timesteps is not None else max(1, len(self.env.dataset.dates))
        for _ in tqdm(range(max_steps), desc="Evaluation", unit="step"):
            action_ppo, _ = self.agent_ppo.predict(state_ppo, deterministic=True)
            action_dqn = self._select_dqn_action(state_dqn, deterministic=True)
            next_obs, reward_ppo, terminated, truncated, info = self.env.step(action_ppo, action_dqn)
            reward_dqn = float(info.get("reward_dqn", info.get("delta_sr", 0.0)))
            results.append(self._build_step_result(info, reward_ppo, reward_dqn))
            state_ppo, state_dqn = next_obs
            if terminated or truncated:
                break
        return results

    def train(self, total_episodes):
        """
        严格按照论文要求进行 500 轮（Episodes）训练。
        """
        ppo_buffer = self._empty_ppo_buffer()
        final_episode_results = []
        
        # 使用 tqdm 显示 Episode 进度
        pbar_episode = tqdm(range(total_episodes), desc="Training Episodes", unit="ep")
        
        for ep_idx in pbar_episode:
            obs, _ = self.env.reset()
            state_ppo, state_dqn = obs
            episode_results = []
            done = False
            
            # 每一轮内的交易步数由环境决定（terminated/truncated）
            while not done:
                action_ppo, log_prob_ppo, value_ppo = self.sample_ppo_action(state_ppo)
                action_dqn = self._select_dqn_action(state_dqn, deterministic=False)

                next_obs, reward_ppo, terminated, truncated, info = self.env.step(action_ppo, action_dqn)
                next_state_ppo, next_state_dqn = next_obs

                reward_dqn = float(info.get("reward_dqn", info.get("delta_sr", 0.0)))
                done = bool(terminated or truncated)
                
                # 存储 PPO 和 DQN 的经验
                self._append_ppo_transition(
                    ppo_buffer, state_ppo, action_ppo, log_prob_ppo, reward_ppo, value_ppo, done
                )
                self.store_dqn_transition(state_dqn, action_dqn, reward_dqn, next_state_dqn, done)
                
                # 更新 PPO 策略
                ppo_buffer = self._update_ppo_if_needed(ppo_buffer, done, next_state_ppo)

                step_result = self._build_step_result(info, reward_ppo, reward_dqn)
                episode_results.append(step_result)
                
                state_ppo, state_dqn = next_state_ppo, next_state_dqn
            
            # 记录最后一轮的结果用于返回分析
            if ep_idx == total_episodes - 1:
                final_episode_results = episode_results
            
            # 更新进度条信息
            avg_ret = np.mean([r["portfolio_return"] for r in episode_results])
            pbar_episode.set_postfix({"AvgRet": f"{avg_ret:.4f}"})

        return final_episode_results
