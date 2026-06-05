
import gymnasium as gym
import numpy as np
import pandas as pd
from collections import deque
from gymnasium import spaces
from scipy.special import softmax

class DualUniverseDataset:
    def __init__(self, existing_df, extended_df):
        """
        existing_df: 主宇宙数据，列包含 [date, tic, close, ...]
        extended_df: 扩展宇宙数据，列包含 [date, tic, close, ...]
        """
        existing_df = self._standardize_df(existing_df)
        extended_df = self._standardize_df(extended_df)
        self.existing_df = existing_df.sort_values(['date', 'tic']).reset_index(drop=True)
        self.extended_df = extended_df.sort_values(['date', 'tic']).reset_index(drop=True)
        
        self.existing_tics = self.existing_df.tic.unique().tolist()
        self.extended_tics = self.extended_df.tic.unique().tolist()
        
        self.dates = self.existing_df.date.unique()
        self._align_time_index()
        self._build_close_pivots()
    
    def _standardize_df(self, df):
        df = df.copy()
        rename_map = {}
        for c in df.columns:
            lc = str(c).lower().strip()
            if lc in ("tic", "symbol", "ticker"):
                rename_map[c] = "tic"
            elif lc in ("date", "datetime"):
                rename_map[c] = "date"
            elif lc in ("close", "adj close", "adj_close"):
                rename_map[c] = "close"
        if rename_map:
            df = df.rename(columns=rename_map)
        required = ["tic", "date", "close"]
        for r in required:
            if r not in df.columns:
                raise ValueError(f"Missing required column: {r}")
        return df
        
    def _align_time_index(self):
        # 确保两个宇宙使用相同日期索引
        common_dates = np.intersect1d(self.existing_df.date.unique(), self.extended_df.date.unique())
        if len(common_dates) == 0:
            raise ValueError("No common dates between existing and extended universes after alignment.")
        self.existing_df = self.existing_df[self.existing_df.date.isin(common_dates)]
        self.extended_df = self.extended_df[self.extended_df.date.isin(common_dates)]
        self.dates = sorted(common_dates)

    def _build_close_pivots(self):
        self.existing_close_pivot = self.existing_df.pivot(index='date', columns='tic', values='close')
        self.extended_close_pivot = self.extended_df.pivot(index='date', columns='tic', values='close')
        self.existing_close_pivot = self.existing_close_pivot.reindex(columns=self.existing_tics)
        self.extended_close_pivot = self.extended_close_pivot.reindex(columns=self.extended_tics)
        
        # 新增：构建收益率 Pivot 矩阵用于协方差计算
        self.existing_return_pivot = self.existing_df.pivot(index='date', columns='tic', values='pct_change')
        self.extended_return_pivot = self.extended_df.pivot(index='date', columns='tic', values='pct_change')
        self.existing_return_pivot = self.existing_return_pivot.reindex(columns=self.existing_tics).fillna(0.0)
        self.extended_return_pivot = self.extended_return_pivot.reindex(columns=self.extended_tics).fillna(0.0)

    def get_data(self, t):
        date = self.dates[t]
        existing = self.existing_df[self.existing_df.date == date]
        extended = self.extended_df[self.extended_df.date == date]
        return existing, extended

    def get_covariance(self, t, universe, window_size):
        if universe == "existing":
            pivot = self.existing_close_pivot # 修改：使用收盘价矩阵
            n_assets = len(self.existing_tics)
        else:
            pivot = self.extended_close_pivot # 修改：使用收盘价矩阵
            n_assets = len(self.extended_tics)
        end_idx = min(t, len(self.dates) - 1)
        start_idx = max(0, end_idx - window_size + 1)
        date_window = self.dates[start_idx:end_idx + 1]
        price_window = pivot.loc[date_window]
        if price_window.shape[0] < 2:
            return np.zeros((n_assets, n_assets), dtype=np.float32)
        # 返回收盘价的协方差矩阵
        return price_window.cov().fillna(0.0).values.astype(np.float32)

class FinXploreEnv(gym.Env):
    def __init__(self, dataset, config):
        super().__init__()
        self.dataset = dataset
        self.config = config
        self.kappa = config['interaction']['kappa']
        self.ppo_action_includes_kappa = bool(config['env'].get('ppo_action_includes_kappa', True))
        self.window_size = config['env']['window_size']
        self.min_window = int(config['interaction'].get('min_window', 60))
        self.reward_type = config['interaction'].get('reward_type', 'delta_sharpe')
        self.reward_scaling = float(config['env'].get('reward_scaling', 1.0))
        self.transaction_cost_pct = config['env'].get('transaction_cost_pct', 0.0005)
        self.include_returns_in_state = bool(config['env'].get('include_returns_in_state', True))
        self.include_covariance_in_state = bool(config['env'].get('include_covariance_in_state', True))
        self.include_agent_context_state = bool(config['env'].get('include_agent_context_state', True))
        # LLM增加：读取情绪配置并启用状态与动作调制
        llm_cfg = config.get('llm', {})
        self.llm_enabled = bool(llm_cfg.get('enabled', False))
        self.llm_sentiment_col = llm_cfg.get('sentiment_col', 'llm_sentiment')
        self.llm_neutral_level = float(llm_cfg.get('neutral_level', 3.0))
        self.llm_include_state = bool(llm_cfg.get('include_sentiment_in_state', True))
        self.llm_dqn_reward_eta = float(llm_cfg.get('dqn_reward_eta', 0.0))# DQN 奖励调制系数
        self.hmax = float(config['env'].get('hmax', 100.0))# 最大持仓量
        
        sentiment_levels = llm_cfg.get('modulation_levels', [0.90, 0.95, 1.00, 1.05, 1.10])
        self.llm_modulation_levels = np.asarray(sentiment_levels, dtype=np.float32)
        
        self.n_existing = len(dataset.existing_tics)
        self.n_extended = len(dataset.extended_tics)
        self.feature_cols = self._build_feature_cols()
        self.n_features = len(self.feature_cols)
        self.cov_window_size = max(self.window_size, self.min_window)

        ppo_action_dim = self.n_existing + 1 if self.ppo_action_includes_kappa else self.n_existing
        self.action_space_ppo = spaces.Box(low=0, high=1, shape=(ppo_action_dim,), dtype=np.float32)
        self.action_space_dqn = spaces.Discrete(self.n_extended)
        ppo_dim, dqn_dim = self._get_observation_dims()
        self.observation_space_ppo = spaces.Box(low=-np.inf, high=np.inf, shape=(ppo_dim,), dtype=np.float32)
        self.observation_space_dqn = spaces.Box(low=-np.inf, high=np.inf, shape=(dqn_dim,), dtype=np.float32)

        self.action_space = self.action_space_ppo
        self.observation_space = self.observation_space_ppo

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        min_required = self.cov_window_size + 2
        if len(self.dataset.dates) < min_required:# 确保有足够的日期进行初始化
            raise ValueError(f"Not enough dates for reset: {len(self.dataset.dates)} < {min_required}")
        self.t = self.cov_window_size# 初始化时间步为窗口大小
        self.portfolio_history = []# 记录持仓历史
        self.last_w = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        self.return_window = deque(maxlen=self.min_window)
        return self._get_obs(), {}

    def _build_feature_cols(self):
        feature_cols = [c for c in self.dataset.existing_df.columns if c not in ['date', 'tic', 'pct_change']]
        if self.include_returns_in_state:
            feature_cols.append('pct_change')
        return feature_cols

    def _get_observation_dims(self):
        ppo_dim = self.n_existing * self.n_features
        if self.include_covariance_in_state:
            ppo_dim += self.n_existing * self.n_existing
        if self.include_agent_context_state:
            # 严格对齐论文：移除历史收益率序列长度 (self.min_window)，仅保留持仓权重 (n_existing + n_extended) 和 2 个统计特征
            ppo_dim += (self.n_existing + self.n_extended) + 2
        # LLM增加：将主宇宙情绪拼接到PPO状态
        if self.llm_enabled and self.llm_include_state:
            ppo_dim += self.n_existing
        dqn_dim = ppo_dim + self.n_extended
        # LLM增加：将次宇宙情绪拼接到DQN状态
        if self.llm_enabled and self.llm_include_state:
            dqn_dim += self.n_extended
        return ppo_dim, dqn_dim

    def _get_obs(self):
        # 确保观测时间步合法，至少为0
        obs_t = max(self.t - 1, 0)
        # 获取当前时间步的主宇宙与扩展宇宙数据
        existing_data, extended_data = self.dataset.get_data(obs_t)
        # 初始化PPO观测列表：主宇宙特征展平
        obs_ppo_parts = [existing_data[self.feature_cols].values.flatten().astype(np.float32)]
        # 若配置包含协方差，则拼接主宇宙协方差矩阵（展平）
        if self.include_covariance_in_state:
            cov_existing = self.dataset.get_covariance(obs_t, "existing", self.cov_window_size)
            obs_ppo_parts.append(cov_existing.flatten().astype(np.float32))
        # 若配置包含代理上下文，则拼接持仓、滚动收益及统计量
        if self.include_agent_context_state:
            context = self._build_agent_context()
            obs_ppo_parts.append(context)
        # LLM增加：情绪向量进入状态（初始化/更新共用）
        existing_sentiment, extended_sentiment = self._get_llm_sentiment_vectors(obs_t)
        if self.llm_enabled and self.llm_include_state:
            obs_ppo_parts.append(existing_sentiment.astype(np.float32))
        # 合并所有PPO观测片段
        obs_ppo = np.concatenate(obs_ppo_parts).astype(np.float32)
        # 扩展宇宙当日收益作为DQN额外输入
        obs_dqn_ext = extended_data['pct_change'].values.astype(np.float32)
        obs_dqn_parts = [obs_ppo, obs_dqn_ext]
        # LLM增加：扩展宇宙情绪向量也拼接到DQN观测
        if self.llm_enabled and self.llm_include_state:
            obs_dqn_parts.append(extended_sentiment.astype(np.float32))
        # 合并所有DQN观测片段
        obs_dqn = np.concatenate(obs_dqn_parts).astype(np.float32)
        # 返回PPO与DQN观测
        return obs_ppo, obs_dqn

    # LLM增加：根据情绪等级(1~5)生成调制因子
    def _sentiment_to_modulation_factor(self, sentiments):
        levels = np.clip(np.round(sentiments).astype(np.int32), 1, 5)
        return self.llm_modulation_levels[levels - 1].astype(np.float32)

    # LLM增加：从当期横截面提取主宇宙与次宇宙情绪
    def _get_llm_sentiment_vectors(self, t):
        neutral_existing = np.full(self.n_existing, self.llm_neutral_level, dtype=np.float32)
        neutral_extended = np.full(self.n_extended, self.llm_neutral_level, dtype=np.float32)
        if not self.llm_enabled:
            return neutral_existing, neutral_extended
        existing_data, extended_data = self.dataset.get_data(t)
        if self.llm_sentiment_col not in existing_data.columns or self.llm_sentiment_col not in extended_data.columns:
            return neutral_existing, neutral_extended
        # 从主宇宙与扩展宇宙数据中提取情绪等级
        existing_map = dict(zip(existing_data['tic'], existing_data[self.llm_sentiment_col]))
        extended_map = dict(zip(extended_data['tic'], extended_data[self.llm_sentiment_col]))
        existing_sentiment = np.array(
            [existing_map.get(tic, self.llm_neutral_level) for tic in self.dataset.existing_tics],
            dtype=np.float32
        )
        extended_sentiment = np.array(
            [extended_map.get(tic, self.llm_neutral_level) for tic in self.dataset.extended_tics],
            dtype=np.float32
        )
    
        existing_sentiment = np.clip(existing_sentiment, 1.0, 5.0)
        extended_sentiment = np.clip(extended_sentiment, 1.0, 5.0)
        return existing_sentiment, extended_sentiment

    # LLM增加：按 a_i' = int(a_i * k_i * hmax) 进行交易尺度转换并回到权重空间
    def _apply_llm_weight_modulation(self, w_existing, existing_sentiment):
        if not self.llm_enabled:
            return w_existing.astype(np.float32), np.zeros_like(w_existing, dtype=np.float32), np.ones_like(w_existing, dtype=np.float32)
        modulation = self._sentiment_to_modulation_factor(existing_sentiment)
        scaled_action = np.floor(w_existing * modulation * self.hmax).astype(np.float32)
        scaled_sum = float(np.sum(scaled_action))
        if scaled_sum <= 1e-12:
            return w_existing.astype(np.float32), scaled_action, modulation
        adjusted_w = scaled_action / scaled_sum
        return adjusted_w.astype(np.float32), scaled_action, modulation
    
    #构建一个包含 状态特征 的上下文向量，供强化学习 agent 决策使用。
    def _build_agent_context(self):
        # 严格对齐论文：移除 60 天历史收益率序列。
        # 仅保留：1. 当前资产权重（瞬时状态） 2. 组合收益的均值和标准差（作为当前时刻的统计特征）
        mean_return = np.mean(self.return_window) if len(self.return_window) > 0 else 0.0
        std_return = np.std(self.return_window) if len(self.return_window) > 0 else 0.0
        return np.concatenate(
            [
                self.last_w.astype(np.float32), # 当前账户权重（瞬时持仓比例）
                np.array([mean_return, std_return], dtype=np.float32) # 瞬时统计特征
            ]
        ).astype(np.float32)

    def compute_sharpe(self, returns):
        if len(returns) < 2: return 0.0
        std = np.std(returns)
        if std < 1e-9: return 0.0
        return np.mean(returns) / std * np.sqrt(252)

    def _collect_historical_returns(self):
        """
        使用 Pivot 矩阵快速收集历史收益数据，用于计算组合收益和夏普比率
        """
        start_idx = self.t - self.window_size
        end_idx = self.t # 不包含当前时刻 t
        
        # 使用 Pivot 矩阵进行切片，效率更高
        hist_existing = self.dataset.existing_return_pivot.iloc[start_idx:end_idx].values
        hist_extended = self.dataset.extended_return_pivot.iloc[start_idx:end_idx].values
        
        # 获取当日（t 时刻）收益
        ex_now, ext_now = self.dataset.get_data(self.t)
        r_existing_t = ex_now['pct_change'].values
        r_extended_t = ext_now['pct_change'].values
        
        return hist_existing, hist_extended, r_existing_t, r_extended_t
    #计算如果不加入新资产，当前投资组合在历史窗口内的总收益序列。
    def _compute_interaction_signal(self, hist_existing, hist_extended, w_existing, a_star_idx, kappa_value):
        port_returns_current = np.dot(hist_existing, w_existing)
        # 计算当前组合夏夏普比率
        sr_current = self.compute_sharpe(port_returns_current)
        # 计算加入新资产后的夏普比率
        _, port_returns_new = self._reoptimize_portfolio(
            port_returns_current, hist_extended[:, a_star_idx], w_existing, a_star_idx, kappa_value
        )
        sr_new = self.compute_sharpe(port_returns_new)
        return sr_new - sr_current

    def _reoptimize_portfolio(self, portfolio_returns_current, new_asset_returns, w_existing, a_star_idx, kappa_value):
        candidate_weight = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        candidate_weight[:self.n_existing] = w_existing * (1 - kappa_value)
        candidate_weight[self.n_existing + a_star_idx] = kappa_value
        reoptimized_portfolio_returns = (1 - kappa_value) * portfolio_returns_current + kappa_value * new_asset_returns
        return candidate_weight, reoptimized_portfolio_returns

    def _build_current_weight(self, w_existing, a_star_idx, accept, kappa_value):
        current_w = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        if accept:
            #若 accept=True：现有资产权重整体按 (1 - kappa_value) 比例缩放，并为该新资产分配固定的 kappa_value 权重。
            current_w[:self.n_existing] = w_existing * (1 - kappa_value)
            current_w[self.n_existing + a_star_idx] = kappa_value
            return current_w
        current_w[:self.n_existing] = w_existing
        return current_w

    def _compute_final_return(self, current_w, r_existing_t, r_extended_t):
        return float(
            np.dot(current_w[:self.n_existing], r_existing_t)
            + np.dot(current_w[self.n_existing:], r_extended_t)
        )

    def _parse_ppo_action(self, action_ppo):
        """
        将 PPO 原始动作向量解析为：
        1) 主宇宙资产权重 w_existing（已归一化）
        2) 新资产权重 kappa_value（若动作维度包含 kappa，否则使用配置默认值）
        参数
        ----
        action_ppo : np.ndarray
            原始动作向量，长度 = n_existing (+1 若包含 kappa)
        
        返回
        ----
        w_existing : np.ndarray, shape=(n_existing,)
            归一化后的主宇宙资产权重
        kappa_value : float
            分配给新资产的权重比例
        """
        # 将原始动作通过 softmax 转换为概率分布
        weights = softmax(action_ppo)
        # 若动作空间包含 kappa（最后一个元素）
        if self.ppo_action_includes_kappa:
            # 提取主宇宙权重段
            w_existing_raw = weights[:self.n_existing]
            # 提取 kappa 值
            kappa_value = float(weights[-1])
            # 对主宇宙权重做归一化
            weight_sum = np.sum(w_existing_raw)
            if weight_sum > 1e-12:
                w_existing = w_existing_raw / weight_sum
            else:
                # 若全零则使用等权
                w_existing = np.full(self.n_existing, 1.0 / self.n_existing, dtype=np.float32)
            return w_existing.astype(np.float32), kappa_value
        # 动作空间不包含 kappa，直接使用全部权重作为主宇宙权重
        return weights.astype(np.float32), float(self.kappa)

    def _apply_transaction_cost(self, current_w, final_return):
        if not hasattr(self, "last_w"):
            self.last_w = np.zeros(self.n_existing + self.n_extended)
        turnover = np.sum(np.abs(current_w - self.last_w))
        transaction_cost = turnover * self.transaction_cost_pct
        final_return -= transaction_cost
        self.last_w = current_w.astype(np.float32).copy()
        return final_return

    def _compute_ppo_reward(self):
        if len(self.return_window) < 2: # 修改：降低触发门槛，从 min_window 改为 2
            return 0.0
        return self.compute_sharpe(list(self.return_window))

    def _compute_dqn_reward(self, delta_sr, selected_sentiment):
        if self.reward_type == "delta_sharpe":
            # LLM增加：次宇宙奖励中加入情绪先验项 eta * s_a
            return delta_sr + self.llm_dqn_reward_eta * selected_sentiment
        raise ValueError(f"Unsupported reward_type: {self.reward_type}")

    # LLM增加：提供次宇宙情绪先验给DQN执行Q偏置
    def get_extended_sentiment_prior(self):
        # 使用 t-1 时刻的情绪作为先验，避免数据泄露
        sentiment_t = max(self.t - 1, 0)
        _, extended_sentiment = self._get_llm_sentiment_vectors(sentiment_t)
        return extended_sentiment

    def step(self, action_ppo, action_dqn):
        w_existing, kappa_value = self._parse_ppo_action(action_ppo)
        #使用 t-1 时刻的情绪来调制 t 时刻的权重，避免数据泄露
        sentiment_t = max(self.t - 1, 0)
        existing_sentiment, extended_sentiment = self._get_llm_sentiment_vectors(sentiment_t)
        w_existing, scaled_action, modulation = self._apply_llm_weight_modulation(w_existing, existing_sentiment)
        hist_existing, hist_extended, r_existing_t, r_extended_t = self._collect_historical_returns()
        a_star_idx = int(action_dqn)
        delta_sr = self._compute_interaction_signal(hist_existing, hist_extended, w_existing, a_star_idx, kappa_value)
        
        # 根据交互信号决定是否接受新资产：若delta_sr>0则接受，否则拒绝
        accept = delta_sr > 0
        # 构建当前组合权重：若接受则按kappa值分配新资产权重，否则保持原主宇宙权重
        current_w = self._build_current_weight(w_existing, a_star_idx, accept, kappa_value)
        # 计算当前权重下的组合收益（主宇宙+扩展宇宙）
        final_return = self._compute_final_return(current_w, r_existing_t, r_extended_t)
        # 扣除交易成本后得到最终收益
        final_return = self._apply_transaction_cost(current_w, final_return)
        # 记录组合收益历史用于后续分析
        self.portfolio_history.append(final_return)
        # 将收益加入滑动窗口用于计算夏普比率
        self.return_window.append(final_return)
        # 计算奖励=主宇宙奖励+次宇宙奖励*eta*情绪先验项
        reward_ppo = self._compute_ppo_reward() * self.reward_scaling
        selected_sentiment = float(extended_sentiment[a_star_idx]) if len(extended_sentiment) > a_star_idx else self.llm_neutral_level
        reward_dqn = self._compute_dqn_reward(delta_sr, selected_sentiment) * self.reward_scaling

        self.t += 1
        terminated = self.t >= len(self.dataset.dates) - 1

        info = {
            "date": self.dataset.dates[self.t],
            "portfolio_return": final_return,
            "delta_sr": delta_sr,
            "reward_dqn": reward_dqn,
            "accept": accept,
            "selected_sentiment": selected_sentiment,
            "llm_modulation_mean": float(np.mean(modulation)),
            "llm_scaled_action_sum": float(np.sum(scaled_action)),
            "selected_asset": self.dataset.extended_tics[a_star_idx] if hasattr(self.dataset, 'extended_tics') else str(a_star_idx)
        }

        return self._get_obs(), reward_ppo, terminated, False, info
