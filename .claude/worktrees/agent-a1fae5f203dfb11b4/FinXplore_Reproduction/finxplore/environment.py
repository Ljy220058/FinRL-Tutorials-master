"""FinXplore 的 Gymnasium 投资组合环境。

这里是论文复现最核心的“交互规则”：PPO 负责给已有资产分配权重，
DQN 负责从扩展资产池里挑一个候选资产，环境用 delta Sharpe 判断是否接纳它。

一个 step 的概念流程：
1. PPO 输出已有资产权重，以及可选的 kappa。
2. DQN 输出一个整数，表示选中哪个 extended asset。
3. 环境用过去 window_size 天收益模拟“加入该资产前后”的 Sharpe。
4. 如果 Sharpe 提升，即 delta Sharpe > 0，则把该资产加入当期组合。
5. 用当日真实收益计算 portfolio_return，并把 PPO/DQN 奖励返回给智能体。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from scipy.special import expit, softmax


@dataclass
class DualAgentAction:
    """一次 FinXplore 环境交互所需的双智能体动作。

    ICAIF/ACM artifact 审查时，代码接口需要让研究假设清楚可见。
    这里显式把 PPO 动作和 DQN 动作打包，避免审稿人误以为这是标准单智能体 Gym step。

    Attributes:
        ppo: PPO portfolio-allocation agent 输出的连续动作。
        dqn: DQN opportunity-discovery agent 输出的离散候选资产编号。
    """

    ppo: np.ndarray
    # dqn 是 extended_tics 的下标。例如 dqn=0 表示选择第 0 个候选资产。
    dqn: int


@dataclass
class DualUniverseDataset:
    """对齐后的双资产宇宙数据集。

    existing_df 表示当前组合已有资产，extended_df 表示待探索的新资产。
    环境要求两边必须有共同交易日期，否则 PPO/DQN 每一步无法同步比较收益。

    这个类不是训练模型，而是做数据组织：把长表 DataFrame 变成按 date/tic
    可快速查询的结构，避免环境每一步反复做昂贵的数据透视。
    """

    existing_df: pd.DataFrame
    extended_df: pd.DataFrame

    def __post_init__(self) -> None:
        # 先统一列名和排序，再建立时间轴与透视表，后续环境按整数 t 快速取数。
        self.existing_df = self._standardize_df(self.existing_df)
        self.extended_df = self._standardize_df(self.extended_df)
        self.existing_df = self.existing_df.sort_values(["date", "tic"]).reset_index(drop=True)
        self.extended_df = self.extended_df.sort_values(["date", "tic"]).reset_index(drop=True)
        # existing_tics / extended_tics 的顺序很重要：后面权重向量、收益向量都按这个顺序对齐。
        self.existing_tics = self.existing_df.tic.unique().tolist()
        self.extended_tics = self.extended_df.tic.unique().tolist()
        # dates 是环境里的时间轴，step() 每调用一次，self.t 就沿着这个时间轴前进一步。
        self.dates = self.existing_df.date.unique()
        self._align_time_index()
        self._build_close_pivots()

    def _standardize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """统一常见行情列名，避免数据源列名差异传导到环境。"""
        frame = df.copy()
        rename_map = {}
        for column in frame.columns:
            lowered = str(column).lower().strip()
            if lowered in ("tic", "symbol", "ticker"):
                rename_map[column] = "tic"
            elif lowered in ("date", "datetime"):
                rename_map[column] = "date"
            elif lowered in ("close", "adj close", "adj_close"):
                rename_map[column] = "close"
        if rename_map:
            frame = frame.rename(columns=rename_map)
        # 环境至少需要知道：哪个资产、哪一天、收盘价。pct_change 会在数据层提前准备。
        for required in ["tic", "date", "close"]:
            if required not in frame.columns:
                raise ValueError(f"Missing required column: {required}")
        return frame

    def _align_time_index(self) -> None:
        """保留两个资产宇宙共有的交易日，保证每一步状态和收益可比较。"""
        common_dates = np.intersect1d(self.existing_df.date.unique(), self.extended_df.date.unique())
        if len(common_dates) == 0:
            raise ValueError("No common dates between existing and extended universes after alignment.")
        self.existing_df = self.existing_df[self.existing_df.date.isin(common_dates)]
        self.extended_df = self.extended_df[self.extended_df.date.isin(common_dates)]
        # sorted 后的日期列表是环境推进顺序。
        self.dates = sorted(common_dates)

    def _build_close_pivots(self) -> None:
        """构造价格和收益率透视表，便于按窗口计算协方差和历史收益。"""
        self.existing_close_pivot = self.existing_df.pivot(index="date", columns="tic", values="close").reindex(columns=self.existing_tics)
        self.extended_close_pivot = self.extended_df.pivot(index="date", columns="tic", values="close").reindex(columns=self.extended_tics)
        # return_pivot 的每一行是一日资产收益向量，和对应 tics 顺序一致。
        self.existing_return_pivot = self.existing_df.pivot(index="date", columns="tic", values="pct_change").reindex(columns=self.existing_tics).fillna(0.0)
        self.extended_return_pivot = self.extended_df.pivot(index="date", columns="tic", values="pct_change").reindex(columns=self.extended_tics).fillna(0.0)

    def get_data(self, t: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """按时间索引取出同一天的 existing/extended 行情截面。"""
        date = self.dates[t]
        existing = self.existing_df[self.existing_df.date == date]
        extended = self.extended_df[self.extended_df.date == date]
        return existing, extended

    def get_covariance(self, t: int, universe: str, window_size: int) -> np.ndarray:
        """计算指定资产宇宙在滚动窗口内的价格协方差矩阵。

        协方差矩阵描述资产之间的共同波动关系。PPO 如果只看单资产指标，
        很难判断组合层面的分散化风险；加入协方差后更接近投资组合优化问题。
        """
        if universe == "existing":
            pivot = self.existing_close_pivot
            n_assets = len(self.existing_tics)
        else:
            pivot = self.extended_close_pivot
            n_assets = len(self.extended_tics)
        end_idx = min(t, len(self.dates) - 1)
        start_idx = max(0, end_idx - window_size + 1)
        # 取 [start_idx, end_idx] 这个闭区间日期窗口来估计风险关系。
        date_window = self.dates[start_idx : end_idx + 1]
        price_window = pivot.loc[date_window]
        if price_window.shape[0] < 2:
            return np.zeros((n_assets, n_assets), dtype=np.float32)
        return price_window.cov().fillna(0.0).values.astype(np.float32)


class FinXploreEnv(gym.Env):
    """PPO + DQN 双智能体组合管理环境。

    PPO 的动作是已有资产权重（可选再加 kappa），DQN 的动作是一个扩展资产编号。
    环境先用历史窗口估计加入候选资产后的 Sharpe 改善，再决定本期组合是否接纳它。

    注意：这里的 DQN 不是直接输出买卖权重，而是做“发现机会”的离散决策。
    它选择哪个候选资产进入审查；是否真正进入组合，由 delta Sharpe 规则判断。
    """

    metadata = {"render_modes": []}

    def __init__(self, dataset: DualUniverseDataset, config: dict[str, Any]):
        super().__init__()
        self.dataset = dataset
        self.config = config
        interaction_cfg = config["interaction"]
        # kappa 表示候选新资产被接纳时分到的组合权重比例。
        # fixed 模式保留旧行为；evidence_conditioned 模式用被选候选资产的证据质量动态定仓位。
        self.kappa = float(interaction_cfg["kappa"])
        self.kappa_mode = str(interaction_cfg.get("kappa_mode", "fixed"))
        if self.kappa_mode not in {"fixed", "evidence_conditioned"}:
            raise ValueError(f"Unsupported interaction.kappa_mode={self.kappa_mode!r}")
        self.kappa_min = float(interaction_cfg.get("kappa_min", 0.0))
        self.kappa_max = float(interaction_cfg.get("kappa_max", self.kappa))
        if self.kappa_max < self.kappa_min:
            raise ValueError("interaction.kappa_max must be >= interaction.kappa_min")
        self.kappa_alpha = float(interaction_cfg.get("kappa_alpha", 3.0))
        self.kappa_beta = float(interaction_cfg.get("kappa_beta", 1.0))
        self.kappa_gamma = float(interaction_cfg.get("kappa_gamma", 2.0))
        self.ppo_action_includes_kappa = bool(config["env"].get("ppo_action_includes_kappa", True))
        self.window_size = int(config["env"]["window_size"])
        # min_window 控制 Sharpe 统计窗口下限，避免样本太短时奖励过于噪声。
        self.min_window = int(interaction_cfg.get("min_window", 60))
        self.reward_type = interaction_cfg.get("reward_type", "delta_sharpe")
        accept_gate_cfg = interaction_cfg.get("accept_gate", {}) or {}
        self.accept_gate_mode = accept_gate_cfg.get("mode", "delta_sharpe")
        self.accept_gate_threshold = float(accept_gate_cfg.get("threshold", 0.0))
        self.accept_gate_lambda_volatility = float(accept_gate_cfg.get("lambda_volatility", 0.0))
        self.accept_gate_lambda_turnover = float(accept_gate_cfg.get("lambda_turnover", 0.0))
        self.accept_gate_lambda_drawdown = float(accept_gate_cfg.get("lambda_drawdown", 0.0))
        self.accept_gate_lambda_uncertainty = float(accept_gate_cfg.get("lambda_uncertainty", 0.0))
        # reward_scaling 只是缩放奖励数值，不改变接受/拒绝候选资产的逻辑。
        self.reward_scaling = float(config["env"].get("reward_scaling", 1.0))
        self.transaction_cost_pct = float(config["env"].get("transaction_cost_pct", 0.0005))
        self.include_returns_in_state = bool(config["env"].get("include_returns_in_state", True))
        # 下面三个开关决定状态里包含哪些信息，可用于做消融实验。
        self.include_covariance_in_state = bool(config["env"].get("include_covariance_in_state", True))
        self.include_agent_context_state = bool(config["env"].get("include_agent_context_state", True))

        llm_cfg = config.get("llm", {})
        # LLM 分支是扩展实验：关闭时环境退化为严格论文复现主线。
        # 它不会改变 existing/extended 的基本机制，只是在状态和奖励上加入情绪先验。
        self.llm_enabled = bool(llm_cfg.get("enabled", False))
        self.llm_sentiment_col = llm_cfg.get("sentiment_col", "llm_sentiment")
        self.llm_state_cols = list(llm_cfg.get("state_cols", []))
        # neutral_level=3 表示中性情绪；缺失情绪时用它填充，避免 NaN 进入模型。
        self.llm_neutral_level = float(llm_cfg.get("neutral_level", 3.0))
        legacy_include_state = bool(llm_cfg.get("include_sentiment_in_state", True))
        self.llm_include_existing_state = bool(llm_cfg.get("include_existing_state", False))
        self.llm_include_extended_state = bool(llm_cfg.get("include_extended_state", legacy_include_state))
        self.llm_enable_ppo_modulation = bool(llm_cfg.get("enable_ppo_modulation", False))
        self.llm_dqn_reward_eta = float(llm_cfg.get("dqn_reward_eta", 0.0))
        self.llm_dqn_prior_min_confidence = float(llm_cfg.get("dqn_prior_min_confidence", llm_cfg.get("min_confidence", 0.4)))
        self.llm_dqn_prior_min_relevance = float(llm_cfg.get("dqn_prior_min_relevance", llm_cfg.get("min_relevance", 0.5)))
        self.llm_impact_score_col = llm_cfg.get("impact_score_col", "news_impact_score")
        self.llm_confidence_col = llm_cfg.get("confidence_col", "confidence")
        self.llm_relevance_col = llm_cfg.get("relevance_col", "ticker_relevance")
        self.llm_no_news_col = llm_cfg.get("no_news_col", "no_news_mask")
        self.llm_effective_impact_col = llm_cfg.get("effective_impact_col", "effective_news_impact")
        self.llm_evidence_quality_col = llm_cfg.get("evidence_quality_col", "evidence_quality")
        self.llm_missing_pattern_col = llm_cfg.get("missing_pattern_col", "missing_pattern_id")
        self.llm_event_view_mode = str(llm_cfg.get("event_view_mode", "asset_state"))
        if self.llm_event_view_mode not in {"asset_state", "dual_view"}:
            raise ValueError(f"Unsupported llm.event_view_mode={self.llm_event_view_mode!r}")
        self.llm_dual_view_event_state = self.llm_event_view_mode == "dual_view"
        self.hmax = float(config["env"].get("hmax", 100.0))
        sentiment_levels = llm_cfg.get("modulation_levels", [0.90, 0.95, 1.00, 1.05, 1.10])
        # modulation_levels[0] 对应情绪 1，modulation_levels[4] 对应情绪 5。
        self.llm_modulation_levels = np.asarray(sentiment_levels, dtype=np.float32)

        # 资产数量决定动作/状态向量维度。
        self.n_existing = len(dataset.existing_tics)
        self.n_extended = len(dataset.extended_tics)
        max_existing_weight = config["env"].get("max_existing_weight")
        self.max_existing_weight = None if max_existing_weight is None else float(max_existing_weight)
        if self.max_existing_weight is not None:
            min_feasible_cap = 1.0 / max(self.n_existing, 1)
            if self.max_existing_weight < min_feasible_cap - 1e-12:
                raise ValueError(
                    "env.max_existing_weight must be at least "
                    f"1 / n_existing ({min_feasible_cap:.6f}); got {self.max_existing_weight:.6f}"
                )
        self.feature_cols = self._build_feature_cols()
        self.n_features = len(self.feature_cols)
        self.cov_window_size = max(self.window_size, self.min_window)

        # PPO 输出连续动作；DQN 输出离散动作，即选择 extended universe 中哪一个资产。
        # stable-baselines3 需要标准 Gym action_space/observation_space，因此这里显式声明。
        ppo_action_dim = self.n_existing + 1 if self.ppo_action_includes_kappa else self.n_existing
        self.action_space_ppo = spaces.Box(low=0, high=1, shape=(ppo_action_dim,), dtype=np.float32)
        self.action_space_dqn = spaces.Discrete(self.n_extended)
        ppo_dim, dqn_dim = self._get_observation_dims()
        # 状态包含收益、技术指标、协方差等数值，范围不固定，所以 low/high 用无穷。
        self.observation_space_ppo = spaces.Box(low=-np.inf, high=np.inf, shape=(ppo_dim,), dtype=np.float32)
        self.observation_space_dqn = spaces.Box(low=-np.inf, high=np.inf, shape=(dqn_dim,), dtype=np.float32)
        self.action_space = self.action_space_ppo
        self.observation_space = self.observation_space_ppo
        # 初始化 t、last_w、return_window，保证环境创建后立即可用。
        self.reset()

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        # 从 warmup 之后开始交易，确保历史窗口足够计算协方差和 Sharpe。
        min_required = self.cov_window_size + 2
        if len(self.dataset.dates) < min_required:
            raise ValueError(f"Not enough dates for reset: {len(self.dataset.dates)} < {min_required}")
        self.t = self.cov_window_size
        # portfolio_history 记录本 episode 内每一步真实组合收益。
        self.portfolio_history: list[float] = []
        # last_w 用于计算换手率和交易成本，长度包含 existing + extended。
        self.last_w = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        # return_window 用于计算 PPO 奖励的滚动 Sharpe。
        self.return_window = deque(maxlen=self.min_window)
        return self._get_obs(), {}

    def _build_feature_cols(self) -> list[str]:
        """确定进入 PPO 状态的资产特征列。"""
        llm_reserved_cols = {
            self.llm_sentiment_col,
            "news_impact_score",
            "confidence",
            "ticker_relevance",
            "no_news_mask",
            "evidence_quality",
            "effective_news_impact",
            "missing_pattern_id",
            "days_since_last_news",
            "confidence_bin",
            "relevance_bin",
            "days_since_last_news_bin",
            *self.llm_state_cols,
        }
        excluded = {"date", "tic", "pct_change", *llm_reserved_cols}
        feature_cols = [column for column in self.dataset.existing_df.columns if column not in excluded]
        if self.include_returns_in_state:
            # pct_change 是当日收益信号；打开后 PPO 能直接看到近期收益。
            feature_cols.append("pct_change")
        return feature_cols

    def _get_observation_dims(self) -> tuple[int, int]:
        """根据配置计算 PPO 与 DQN 的状态维度。

        PPO 状态主要描述已有资产池；DQN 状态在 PPO 状态基础上追加 extended
        资产收益/情绪，因为 DQN 的任务是从候选资产中选一个。
        """
        ppo_dim = self.n_existing * self.n_features
        if self.include_covariance_in_state:
            # n_existing x n_existing 的协方差矩阵被 flatten 后拼到 PPO 状态里。
            ppo_dim += self.n_existing * self.n_existing
        if self.include_agent_context_state:
            # last_w 长度是 existing+extended，额外 2 个数是滚动收益均值和标准差。
            ppo_dim += (self.n_existing + self.n_extended) + 2
        if self.llm_enabled and self.llm_include_existing_state:
            if self.llm_dual_view_event_state:
                ppo_dim += self._ppo_event_view_width()
            else:
                ppo_dim += self.n_existing * self._llm_state_width()
        dqn_dim = ppo_dim + self.n_extended
        if self.llm_enabled and self.llm_include_extended_state:
            if self.llm_dual_view_event_state:
                dqn_dim += self.n_extended * self._dqn_candidate_view_width()
            else:
                dqn_dim += self.n_extended * self._llm_state_width()
        return ppo_dim, dqn_dim

    def _llm_state_width(self) -> int:
        """每个资产进入 observation 的 LLM 状态列数。"""
        return max(1, len(self.llm_state_cols))

    def _ppo_event_view_width(self) -> int:
        """PPO 组合级事件摘要维度。"""
        return 4

    def _dqn_candidate_view_width(self) -> int:
        """DQN 每个候选资产的事件证据维度。"""
        return 4

    def _get_obs(self) -> tuple[np.ndarray, np.ndarray]:
        """构造当前状态：PPO 看已有资产，DQN 额外看扩展资产的候选信息。

        返回值是 ``(obs_ppo, obs_dqn)``，不是标准 Gym 的单一 observation。
        训练循环会分别把它们喂给 PPO 和 DQN。
        """
        obs_t = max(self.t - 1, 0)
        # 状态使用 t-1 的信息，避免在决策时偷看当前 t 的当日收益。
        existing_data, extended_data = self.dataset.get_data(obs_t)
        # existing_data[self.feature_cols] 是二维表，flatten 后成为 PPO 的基础状态向量。
        obs_ppo_parts = [existing_data[self.feature_cols].values.flatten().astype(np.float32)]
        if self.include_covariance_in_state:
            # 协方差给 PPO 提供资产间风险关系，而不仅是单资产指标。
            cov_existing = self.dataset.get_covariance(obs_t, "existing", self.cov_window_size)
            obs_ppo_parts.append(cov_existing.flatten().astype(np.float32))
        if self.include_agent_context_state:
            obs_ppo_parts.append(self._build_agent_context())
        extended_llm_state = None
        candidate_event_view = None
        if self.llm_enabled and self.llm_include_existing_state:
            # LLM 状态作为额外观测，不会替代市场特征。
            if self.llm_dual_view_event_state:
                portfolio_event_view, candidate_event_view = self._get_dual_event_views(obs_t)
                obs_ppo_parts.append(portfolio_event_view.astype(np.float32))
            else:
                existing_llm_state, extended_llm_state = self._get_llm_state_matrices(obs_t)
                obs_ppo_parts.append(existing_llm_state.flatten().astype(np.float32))
        obs_ppo = np.concatenate(obs_ppo_parts).astype(np.float32)
        # DQN 需要知道每个候选扩展资产的近期收益/情绪，以便选择一个 a*。
        obs_dqn_parts = [obs_ppo, extended_data["pct_change"].values.astype(np.float32)]
        if self.llm_enabled and self.llm_include_extended_state:
            if self.llm_dual_view_event_state:
                if candidate_event_view is None:
                    _, candidate_event_view = self._get_dual_event_views(obs_t)
                obs_dqn_parts.append(candidate_event_view.flatten().astype(np.float32))
            else:
                if extended_llm_state is None:
                    _, extended_llm_state = self._get_llm_state_matrices(obs_t)
                obs_dqn_parts.append(extended_llm_state.flatten().astype(np.float32))
        obs_dqn = np.concatenate(obs_dqn_parts).astype(np.float32)
        return obs_ppo, obs_dqn

    def _sentiment_to_modulation_factor(self, sentiments: np.ndarray) -> np.ndarray:
        """把 1-5 的离散情绪等级映射成权重调制系数。"""
        levels = np.clip(np.round(sentiments).astype(np.int32), 1, 5)
        # 情绪等级从 1 开始，而数组下标从 0 开始，所以这里用 levels - 1。
        return self.llm_modulation_levels[levels - 1].astype(np.float32)

    def _get_llm_sentiment_vectors(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """取出某一天 existing/extended 两个宇宙的 LLM 情绪向量。"""
        neutral_existing = np.full(self.n_existing, self.llm_neutral_level, dtype=np.float32)
        neutral_extended = np.full(self.n_extended, self.llm_neutral_level, dtype=np.float32)
        if not self.llm_enabled:
            return neutral_existing, neutral_extended
        existing_data, extended_data = self.dataset.get_data(t)
        if self.llm_sentiment_col not in existing_data.columns or self.llm_sentiment_col not in extended_data.columns:
            # 缺少情绪列时回到中性，保证 no-LLM 和缺失数据都能继续运行。
            return neutral_existing, neutral_extended
        existing_map = dict(zip(existing_data["tic"], existing_data[self.llm_sentiment_col]))
        extended_map = dict(zip(extended_data["tic"], extended_data[self.llm_sentiment_col]))
        # 按 dataset 中固定 ticker 顺序重建情绪向量，保证和权重/收益向量对齐。
        existing_sentiment = np.array([existing_map.get(tic, self.llm_neutral_level) for tic in self.dataset.existing_tics], dtype=np.float32)
        extended_sentiment = np.array([extended_map.get(tic, self.llm_neutral_level) for tic in self.dataset.extended_tics], dtype=np.float32)
        return np.clip(existing_sentiment, 1.0, 5.0), np.clip(extended_sentiment, 1.0, 5.0)

    def _get_llm_state_matrices(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """取出结构化 LLM 状态；未配置 state_cols 时回退到旧的情绪单列。"""
        if not self.llm_state_cols:
            existing_sentiment, extended_sentiment = self._get_llm_sentiment_vectors(t)
            return existing_sentiment.reshape(-1, 1), extended_sentiment.reshape(-1, 1)
        existing_data, extended_data = self.dataset.get_data(t)
        existing_cols = [self._llm_state_column(existing_data, self.dataset.existing_tics, column) for column in self.llm_state_cols]
        extended_cols = [self._llm_state_column(extended_data, self.dataset.extended_tics, column) for column in self.llm_state_cols]
        return np.column_stack(existing_cols).astype(np.float32), np.column_stack(extended_cols).astype(np.float32)

    def _llm_state_column(self, data: pd.DataFrame, tickers: list[str], column: str) -> np.ndarray:
        """按固定 ticker 顺序取单个 LLM 状态列，缺失时使用保守默认值。"""
        default = 1.0 if column == "no_news_mask" else 0.0
        if column not in data.columns:
            return np.full(len(tickers), default, dtype=np.float32)
        value_map = dict(zip(data["tic"], pd.to_numeric(data[column], errors="coerce")))
        return np.array(
            [default if pd.isna(value_map.get(tic, default)) else float(value_map.get(tic, default)) for tic in tickers],
            dtype=np.float32,
        )

    def _derive_event_fields(self, data: pd.DataFrame, tickers: list[str]) -> dict[str, np.ndarray]:
        """Derive coverage-aware event fields without looking at future returns."""
        score = self._llm_state_column(data, tickers, self.llm_impact_score_col)
        confidence = np.clip(self._llm_state_column(data, tickers, self.llm_confidence_col), 0.0, 1.0)
        relevance = np.clip(self._llm_state_column(data, tickers, self.llm_relevance_col), 0.0, 1.0)
        no_news = np.clip(self._llm_state_column(data, tickers, self.llm_no_news_col), 0.0, 1.0)

        if self.llm_evidence_quality_col in data.columns:
            evidence_quality = np.clip(self._llm_state_column(data, tickers, self.llm_evidence_quality_col), 0.0, 1.0)
        else:
            evidence_quality = confidence * relevance * (1.0 - no_news)

        if self.llm_effective_impact_col in data.columns:
            effective_impact = self._llm_state_column(data, tickers, self.llm_effective_impact_col)
        else:
            effective_impact = score * evidence_quality

        if self.llm_missing_pattern_col in data.columns:
            missing_pattern = self._llm_state_column(data, tickers, self.llm_missing_pattern_col)
        else:
            missing_pattern = np.zeros(len(tickers), dtype=np.float32)
            missing_pattern = np.where(no_news >= 0.5, 3.0, missing_pattern)
            missing_pattern = np.where((no_news < 0.5) & (confidence < 0.5), 1.0, missing_pattern)
            missing_pattern = np.where((no_news < 0.5) & (confidence >= 0.5) & (relevance < 0.5), 2.0, missing_pattern)

        return {
            "news_impact_score": score.astype(np.float32),
            "confidence": confidence.astype(np.float32),
            "ticker_relevance": relevance.astype(np.float32),
            "effective_news_impact": effective_impact.astype(np.float32),
            "evidence_quality": evidence_quality.astype(np.float32),
            "missing_pattern_id": missing_pattern.astype(np.float32),
            "no_news_mask": no_news.astype(np.float32),
        }

    def _portfolio_event_view(self, existing_data: pd.DataFrame) -> np.ndarray:
        """Summarize visible existing-universe events for PPO allocation."""
        fields = self._derive_event_fields(existing_data, self.dataset.existing_tics)
        effective = fields["effective_news_impact"]
        evidence = fields["evidence_quality"]
        no_news = fields["no_news_mask"]
        if effective.size == 0:
            return np.zeros(self._ppo_event_view_width(), dtype=np.float32)
        return np.array(
            [
                float(np.mean(effective)),
                float(np.mean(1.0 - no_news)),
                float(np.mean(evidence)),
                float(np.std(effective)),
            ],
            dtype=np.float32,
        )

    def _candidate_event_view(self, extended_data: pd.DataFrame) -> np.ndarray:
        """Return per-candidate event evidence for DQN opportunity scouting."""
        fields = self._derive_event_fields(extended_data, self.dataset.extended_tics)
        return np.column_stack(
            [
                fields["effective_news_impact"],
                fields["evidence_quality"],
                fields["missing_pattern_id"],
                fields["no_news_mask"],
            ]
        ).astype(np.float32)

    def _get_dual_event_views(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Build role-specific event views for PPO and DQN."""
        existing_data, extended_data = self.dataset.get_data(t)
        return self._portfolio_event_view(existing_data), self._candidate_event_view(extended_data)

    def _build_dual_view_diagnostics(self, t: int, a_star_idx: int) -> dict[str, float]:
        """Expose dual-view event fields in step info for trace audits."""
        portfolio_event_view, candidate_event_view = self._get_dual_event_views(t)
        selected = (
            candidate_event_view[a_star_idx]
            if 0 <= a_star_idx < candidate_event_view.shape[0]
            else np.zeros(self._dqn_candidate_view_width(), dtype=np.float32)
        )
        return {
            "portfolio_event_exposure": float(portfolio_event_view[0]),
            "news_coverage_density": float(portfolio_event_view[1]),
            "average_evidence_quality": float(portfolio_event_view[2]),
            "event_dispersion": float(portfolio_event_view[3]),
            "selected_effective_news_impact": float(selected[0]),
            "selected_evidence_quality": float(selected[1]),
            "selected_missing_pattern_id": float(selected[2]),
            "selected_no_news_mask": float(selected[3]),
        }

    def _apply_llm_weight_modulation(
        self,
        w_existing: np.ndarray,
        existing_sentiment: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """用 LLM 情绪轻微调制 PPO 给出的已有资产权重。

        直觉：如果某个已有资产情绪更积极，可以稍微放大 PPO 给它的权重；
        情绪更消极则略微缩小。调制后仍会归一化，保证组合权重合法。
        """
        if not self.llm_enabled or not self.llm_enable_ppo_modulation:
            return (
                w_existing.astype(np.float32),
                (w_existing * self.hmax).astype(np.float32),
                np.ones_like(w_existing, dtype=np.float32),
            )
        modulation = self._sentiment_to_modulation_factor(existing_sentiment)
        # hmax 借鉴 FinRL 的动作缩放思想：先把权重变成离散持仓规模，再归一化。
        scaled_action = np.floor(w_existing * modulation * self.hmax).astype(np.float32)
        scaled_sum = float(np.sum(scaled_action))
        if scaled_sum <= 1e-12:
            # 极端情况下缩放后全为 0，就回退到原 PPO 权重。
            return w_existing.astype(np.float32), scaled_action, modulation
        return (scaled_action / scaled_sum).astype(np.float32), scaled_action, modulation

    def _build_agent_context(self) -> np.ndarray:
        """把上一期组合权重和近期收益统计拼进状态，帮助智能体感知路径依赖。"""
        mean_return = np.mean(self.return_window) if len(self.return_window) > 0 else 0.0
        std_return = np.std(self.return_window) if len(self.return_window) > 0 else 0.0
        return np.concatenate([self.last_w.astype(np.float32), np.array([mean_return, std_return], dtype=np.float32)]).astype(np.float32)

    def compute_sharpe(self, returns: np.ndarray | list[float]) -> float:
        """计算年化 Sharpe，用作奖励和接纳候选资产的核心指标。"""
        returns = np.asarray(returns, dtype=np.float32)
        if len(returns) < 2:
            # 样本太少无法稳定估计波动率，返回 0 避免奖励爆炸。
            return 0.0
        std = np.std(returns)
        if std < 1e-9:
            # 波动率接近 0 时 Sharpe 分母过小，直接返回 0。
            return 0.0
        return float(np.mean(returns) / std * np.sqrt(252))

    def _collect_historical_returns(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """收集历史窗口收益和当前日收益。"""
        start_idx = self.t - self.window_size
        end_idx = self.t
        # 历史窗口用于评估“如果过去一段时间加入候选资产，Sharpe 会不会变好”。
        hist_existing = self.dataset.existing_return_pivot.iloc[start_idx:end_idx].values
        hist_extended = self.dataset.extended_return_pivot.iloc[start_idx:end_idx].values
        ex_now, ext_now = self.dataset.get_data(self.t)
        # 当前日收益用于计算真正发生的 portfolio_return。
        r_existing_t = ex_now["pct_change"].values
        r_extended_t = ext_now["pct_change"].values
        return hist_existing, hist_extended, r_existing_t, r_extended_t

    def _compute_interaction_signal(
        self,
        hist_existing: np.ndarray,
        hist_extended: np.ndarray,
        w_existing: np.ndarray,
        a_star_idx: int,
        kappa_value: float,
    ) -> float:
        """计算 FinXplore 的交互信号：加入候选资产前后的 Sharpe 差值。

        ``delta_sr = sr_new - sr_current``：
        - delta_sr > 0：候选资产改善风险调整收益，环境接纳它。
        - delta_sr <= 0：候选资产没有带来改善，本期只保留 existing 组合。

        这是 FinXplore “发现投资机会”的核心度量。
        """
        port_returns_current = np.dot(hist_existing, w_existing)
        sr_current = self.compute_sharpe(port_returns_current)
        # port_returns_new 是模拟加入 DQN 选中资产后的历史组合收益。
        _, port_returns_new = self._reoptimize_portfolio(port_returns_current, hist_extended[:, a_star_idx], w_existing, a_star_idx, kappa_value)
        sr_new = self.compute_sharpe(port_returns_new)
        return sr_new - sr_current

    def _reoptimize_portfolio(
        self,
        portfolio_returns_current: np.ndarray,
        new_asset_returns: np.ndarray,
        w_existing: np.ndarray,
        a_star_idx: int,
        kappa_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """构造加入候选资产后的模拟组合和历史收益序列。

        这里的 reoptimize 是一个轻量近似：existing 权重整体乘以 ``1-kappa``，
        被 DQN 选中的 extended 资产拿到 ``kappa`` 权重。
        它不是完整二次规划，而是为了快速评估“把新资产加进来是否值得”。
        """
        candidate_weight = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        # existing 部分整体缩小，为候选资产腾出 kappa 权重。
        candidate_weight[: self.n_existing] = w_existing * (1 - kappa_value)
        # extended 部分只有被 DQN 选中的资产拿到 kappa，其余候选资产为 0。
        candidate_weight[self.n_existing + a_star_idx] = kappa_value
        reoptimized_returns = (1 - kappa_value) * portfolio_returns_current + kappa_value * new_asset_returns
        return candidate_weight, reoptimized_returns

    def _max_drawdown(self, returns: np.ndarray | list[float]) -> float:
        """用复利净值曲线计算最大回撤，返回非正数。"""
        returns = np.asarray(returns, dtype=np.float32)
        if returns.size == 0:
            return 0.0
        wealth = np.cumprod(1.0 + returns)
        running_max = np.maximum.accumulate(wealth)
        drawdown = wealth / (running_max + 1e-12) - 1.0
        return float(np.min(drawdown))

    def _selected_llm_evidence(self, t: int, a_star_idx: int) -> dict[str, float]:
        """读取被 DQN 选中候选资产的 LLM 证据质量字段。"""
        defaults = {
            "selected_news_impact_score": 0.0,
            "selected_confidence": 0.0,
            "selected_ticker_relevance": 0.0,
            "selected_no_news_mask": 1.0,
            "selected_evidence_quality": 0.0,
            "selected_effective_score": 0.0,
            "selected_effective_news_impact": 0.0,
        }
        if not self.llm_enabled:
            return defaults
        _, extended_data = self.dataset.get_data(t)
        fields = self._derive_event_fields(extended_data, self.dataset.extended_tics)
        if a_star_idx < 0 or a_star_idx >= len(self.dataset.extended_tics):
            return defaults
        selected_effective = float(fields["effective_news_impact"][a_star_idx])
        return {
            "selected_news_impact_score": float(fields["news_impact_score"][a_star_idx]),
            "selected_confidence": float(fields["confidence"][a_star_idx]),
            "selected_ticker_relevance": float(fields["ticker_relevance"][a_star_idx]),
            "selected_no_news_mask": float(fields["no_news_mask"][a_star_idx]),
            "selected_evidence_quality": float(fields["evidence_quality"][a_star_idx]),
            "selected_effective_score": selected_effective,
            "selected_effective_news_impact": selected_effective,
        }

    def _resolve_kappa_value(self, parsed_kappa: float, evidence: dict[str, float]) -> float:
        """根据配置把 PPO/固定 kappa 或证据条件公式解析成本 step 的最终 kappa。"""
        if self.kappa_mode == "fixed":
            return float(parsed_kappa)

        selected_confidence = float(np.clip(evidence.get("selected_confidence", 0.0), 0.0, 1.0))
        selected_relevance = float(np.clip(evidence.get("selected_ticker_relevance", 0.0), 0.0, 1.0))
        selected_no_news = float(np.clip(evidence.get("selected_no_news_mask", 1.0), 0.0, 1.0))
        fallback_quality = (1.0 - selected_no_news) * selected_confidence * selected_relevance
        evidence_quality = float(np.clip(evidence.get("selected_evidence_quality", fallback_quality), 0.0, 1.0))
        effective_score = float(evidence.get("selected_effective_score", evidence.get("selected_effective_news_impact", 0.0)))
        logit = self.kappa_alpha * effective_score + self.kappa_beta * evidence_quality - self.kappa_gamma * selected_no_news
        return float(self.kappa_min + (self.kappa_max - self.kappa_min) * expit(logit))

    def _compute_accept_decision(
        self,
        delta_sr: float,
        hist_existing: np.ndarray,
        hist_extended: np.ndarray,
        w_existing: np.ndarray,
        a_star_idx: int,
        kappa_value: float,
        evidence: dict[str, float],
    ) -> tuple[bool, dict[str, Any]]:
        """根据配置决定是否接纳 DQN 候选资产，并返回可解释诊断字段。"""
        mode = str(self.accept_gate_mode)
        valid_modes = {
            "delta_sharpe",
            "risk_volatility",
            "risk_volatility_turnover",
            "risk_full",
            "evidence_conditioned_risk",
        }
        if mode not in valid_modes:
            raise ValueError(f"Unsupported accept_gate mode: {mode}")

        port_returns_current = np.dot(hist_existing, w_existing)
        _, port_returns_new = self._reoptimize_portfolio(port_returns_current, hist_extended[:, a_star_idx], w_existing, a_star_idx, kappa_value)

        current_vol = float(np.std(port_returns_current))
        new_vol = float(np.std(port_returns_new))
        marginal_volatility_penalty = max(0.0, new_vol - current_vol) / (current_vol + 1e-9)

        current_mdd = abs(self._max_drawdown(port_returns_current))
        new_mdd = abs(self._max_drawdown(port_returns_new))
        marginal_drawdown_penalty = max(0.0, new_mdd - current_mdd) / (current_mdd + 1e-9)

        reject_weight = self._build_current_weight(w_existing, a_star_idx, False, kappa_value)
        accept_weight = self._build_current_weight(w_existing, a_star_idx, True, kappa_value)
        turnover_if_reject = float(np.sum(np.abs(reject_weight - self.last_w)))
        turnover_if_accept = float(np.sum(np.abs(accept_weight - self.last_w)))
        marginal_turnover_penalty = max(0.0, turnover_if_accept - turnover_if_reject)

        selected_confidence = float(np.clip(evidence.get("selected_confidence", 0.0), 0.0, 1.0))
        selected_relevance = float(np.clip(evidence.get("selected_ticker_relevance", 0.0), 0.0, 1.0))
        selected_no_news = float(np.clip(evidence.get("selected_no_news_mask", 1.0), 0.0, 1.0))
        fallback_quality = (1.0 - selected_no_news) * selected_confidence * selected_relevance
        evidence_quality = float(np.clip(evidence.get("selected_evidence_quality", fallback_quality), 0.0, 1.0))
        uncertainty_penalty = 1.0 - evidence_quality

        volatility_lambda = self.accept_gate_lambda_volatility if mode in {"risk_volatility", "risk_volatility_turnover", "risk_full", "evidence_conditioned_risk"} else 0.0
        turnover_lambda = self.accept_gate_lambda_turnover if mode in {"risk_volatility_turnover", "risk_full", "evidence_conditioned_risk"} else 0.0
        drawdown_lambda = self.accept_gate_lambda_drawdown if mode in {"risk_full", "evidence_conditioned_risk"} else 0.0
        uncertainty_lambda = self.accept_gate_lambda_uncertainty if mode == "evidence_conditioned_risk" else 0.0

        accept_score = (
            float(delta_sr)
            - volatility_lambda * marginal_volatility_penalty
            - turnover_lambda * marginal_turnover_penalty
            - drawdown_lambda * marginal_drawdown_penalty
            - uncertainty_lambda * uncertainty_penalty
        )
        accept_without_gate = float(delta_sr) > 0.0
        accept = accept_score > self.accept_gate_threshold
        diagnostics: dict[str, Any] = {
            "accept_score": float(accept_score),
            "accept_gate_mode": mode,
            "accept_without_gate": bool(accept_without_gate),
            "marginal_volatility_penalty": float(marginal_volatility_penalty),
            "marginal_turnover_penalty": float(marginal_turnover_penalty),
            "marginal_drawdown_penalty": float(marginal_drawdown_penalty),
            "evidence_quality": float(evidence_quality),
            "uncertainty_penalty": float(uncertainty_penalty),
            "selected_confidence": selected_confidence,
            "selected_ticker_relevance": selected_relevance,
            "selected_no_news_mask": selected_no_news,
        }
        return bool(accept), diagnostics

    def _build_current_weight(self, w_existing: np.ndarray, a_star_idx: int, accept: bool, kappa_value: float) -> np.ndarray:
        """根据是否接纳候选资产，生成当前实际组合权重。"""
        current_w = np.zeros(self.n_existing + self.n_extended, dtype=np.float32)
        if accept:
            # 接纳时：existing 缩小，selected extended 加入。
            current_w[: self.n_existing] = w_existing * (1 - kappa_value)
            current_w[self.n_existing + a_star_idx] = kappa_value
        else:
            # 不接纳时：组合只保留 PPO 给出的 existing 权重。
            current_w[: self.n_existing] = w_existing
        return current_w

    def _compute_final_return(self, current_w: np.ndarray, r_existing_t: np.ndarray, r_extended_t: np.ndarray) -> float:
        """用当前权重和当日收益计算组合本期收益。"""
        return float(np.dot(current_w[: self.n_existing], r_existing_t) + np.dot(current_w[self.n_existing :], r_extended_t))

    def _parse_ppo_action(self, action_ppo: np.ndarray) -> tuple[np.ndarray, float]:
        """把 PPO 的连续动作转成合法权重和 kappa。

        PPO 原始输出没有天然满足“权重非负且和为 1”，所以先过 softmax。
        当最后一个维度表示 kappa 时，前 n_existing 维再重新归一化为已有资产权重。
        """
        weights = softmax(action_ppo)
        if self.ppo_action_includes_kappa:
            # 最后一维被解释成 kappa，前面 n_existing 维解释成 existing 权重。
            w_existing_raw = weights[: self.n_existing]
            kappa_value = float(weights[-1])
            weight_sum = float(np.sum(w_existing_raw))
            if weight_sum > 1e-12:
                w_existing = w_existing_raw / weight_sum
            else:
                # 极端数值保护：如果前面权重和太小，回退到等权。
                w_existing = np.full(self.n_existing, 1.0 / self.n_existing, dtype=np.float32)
            return w_existing.astype(np.float32), kappa_value
        return weights.astype(np.float32), float(self.kappa)

    def _apply_existing_weight_cap(self, w_existing: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Optionally cap single existing-asset exposure with water filling."""
        weights = np.asarray(w_existing, dtype=np.float64).reshape(-1)
        weight_sum = float(np.sum(weights))
        if weight_sum > 1e-12:
            weights = weights / weight_sum
        else:
            weights = np.full(self.n_existing, 1.0 / self.n_existing, dtype=np.float64)
        before_max = float(np.max(weights)) if weights.size else 0.0
        if self.max_existing_weight is None:
            return weights.astype(np.float32), {
                "existing_weight_cap_enabled": False,
                "existing_weight_cap_value": 0.0,
                "max_existing_weight_before_cap": before_max,
                "max_existing_weight_after_cap": before_max,
                "existing_weight_cap_active": False,
            }

        cap = float(self.max_existing_weight)
        if before_max <= cap + 1e-12:
            capped = weights
        else:
            capped = np.zeros_like(weights)
            free = np.ones(weights.shape[0], dtype=bool)
            remaining_mass = 1.0
            while np.any(free):
                free_indices = np.flatnonzero(free)
                free_original = weights[free]
                free_sum = float(np.sum(free_original))
                if free_sum <= 1e-12:
                    capped[free_indices] = remaining_mass / len(free_indices)
                    break
                allocation = remaining_mass * free_original / free_sum
                over_cap = allocation > cap + 1e-12
                if not np.any(over_cap):
                    capped[free_indices] = allocation
                    break
                capped_indices = free_indices[over_cap]
                capped[capped_indices] = cap
                free[capped_indices] = False
                remaining_mass -= cap * len(capped_indices)
                if remaining_mass <= 1e-12:
                    break
            capped_sum = float(np.sum(capped))
            if capped_sum > 1e-12:
                capped = capped / capped_sum
        after_max = float(np.max(capped)) if capped.size else 0.0
        return capped.astype(np.float32), {
            "existing_weight_cap_enabled": True,
            "existing_weight_cap_value": cap,
            "max_existing_weight_before_cap": before_max,
            "max_existing_weight_after_cap": after_max,
            "existing_weight_cap_active": bool(before_max > cap + 1e-12),
        }

    def _apply_transaction_cost(self, current_w: np.ndarray, final_return: float) -> float:
        """按换手率扣除交易成本，并记录上一期权重。"""
        turnover = np.sum(np.abs(current_w - self.last_w))
        # 成本 = 换手率 x 交易成本率；换仓越大，收益扣得越多。
        final_return -= turnover * self.transaction_cost_pct
        self.last_w = current_w.astype(np.float32).copy()
        return float(final_return)

    def _compute_ppo_reward(self) -> float:
        """PPO 的奖励使用近期组合收益 Sharpe，鼓励整体风险调整收益。"""
        if len(self.return_window) < 2:
            return 0.0
        return self.compute_sharpe(list(self.return_window))

    def _compute_dqn_reward_audit(
        self,
        delta_sr: float,
        selected_sentiment: float,
        accept: bool,
        kappa_value: float,
        selected_extended_return: float,
    ) -> dict[str, float | str]:
        """Compute DQN reward and expose mode-specific audit components."""
        mode = str(self.reward_type)
        llm_component = float(self.llm_dqn_reward_eta * selected_sentiment)
        delta_component = float(delta_sr)
        # realized_candidate_contribution intentionally keeps the reward pure; LLM is audit-only here.
        realized_contribution = float(kappa_value * selected_extended_return) if accept else 0.0

        if mode == "delta_sharpe":
            raw_reward = delta_component + llm_component
        elif mode == "realized_candidate_contribution":
            raw_reward = realized_contribution
        else:
            raise ValueError(f"Unsupported interaction.reward_type={mode!r}")

        scaled_reward = float(raw_reward * self.reward_scaling)
        return {
            "dqn_reward_mode": mode,
            "dqn_reward_raw": float(raw_reward),
            "dqn_reward_scaled": scaled_reward,
            "dqn_reward_delta_sharpe_component": delta_component,
            "dqn_reward_realized_candidate_contribution": realized_contribution,
            "dqn_reward_llm_sentiment_component": llm_component,
        }

    def get_extended_llm_prior(self, t: int | None = None) -> np.ndarray:
        """返回 gated structured LLM prior，供 DQN Q 值轻微偏置使用。"""
        prior_t = max(self.t - 1, 0) if t is None else int(t)
        if not self.llm_enabled:
            return np.zeros(self.n_extended, dtype=np.float32)
        _, extended_data = self.dataset.get_data(prior_t)
        score = self._llm_state_column(extended_data, self.dataset.extended_tics, self.llm_impact_score_col)
        confidence = self._llm_state_column(extended_data, self.dataset.extended_tics, self.llm_confidence_col)
        relevance = self._llm_state_column(extended_data, self.dataset.extended_tics, self.llm_relevance_col)
        no_news = self._llm_state_column(extended_data, self.dataset.extended_tics, self.llm_no_news_col)
        gate = (
            (no_news <= 0.0)
            & (confidence >= self.llm_dqn_prior_min_confidence)
            & (relevance >= self.llm_dqn_prior_min_relevance)
        )
        return np.where(gate, score, 0.0).astype(np.float32)

    def _build_llm_prior_diagnostics(self, prior: np.ndarray, a_star_idx: int) -> dict[str, Any]:
        """把 LLM prior 的实际作用记录到 info，便于回测后解释动作来源。"""
        if prior.size == 0:
            return {
                "llm_prior_selected": 0.0,
                "llm_prior_max_asset": None,
                "llm_prior_max_value": 0.0,
                "llm_gate_pass_count": 0,
            }
        max_idx = int(np.argmax(prior))
        return {
            "llm_prior_selected": float(prior[a_star_idx]) if a_star_idx < prior.size else 0.0,
            "llm_prior_max_asset": self.dataset.extended_tics[max_idx],
            "llm_prior_max_value": float(prior[max_idx]),
            "llm_gate_pass_count": int(np.count_nonzero(prior)),
        }

    def get_extended_sentiment_prior(self) -> np.ndarray:
        """给智能体层读取候选资产情绪先验，用于 LLM 扩展的 Q 值偏置。"""
        sentiment_t = max(self.t - 1, 0)
        _, extended_sentiment = self._get_llm_sentiment_vectors(sentiment_t)
        return extended_sentiment

    def _coerce_dual_action(
        self,
        action: DualAgentAction | tuple[np.ndarray, int] | np.ndarray,
        action_dqn: int | None = None,
    ) -> DualAgentAction:
        """把外部输入统一转成 DualAgentAction。

        推荐新代码使用 ``DualAgentAction(ppo=..., dqn=...)``。
        为了不破坏旧实验脚本，这里仍兼容历史调用 ``step(action_ppo, action_dqn)``。
        """
        if isinstance(action, DualAgentAction):
            return action
        if isinstance(action, tuple) and len(action) == 2:
            # 兼容 step((action_ppo, action_dqn)) 这种打包 tuple 写法。
            action_ppo, action_dqn_from_tuple = action
            return DualAgentAction(ppo=np.asarray(action_ppo, dtype=np.float32), dqn=int(action_dqn_from_tuple))
        if action_dqn is None:
            raise ValueError("FinXploreEnv.step requires DualAgentAction or both action_ppo and action_dqn.")
        return DualAgentAction(ppo=np.asarray(action, dtype=np.float32), dqn=int(action_dqn))

    def step(
        self,
        action: DualAgentAction | tuple[np.ndarray, int] | np.ndarray,
        action_dqn: int | None = None,
    ):
        """环境前进一步：解析动作、判断候选资产、计算收益与奖励。

        这个函数是理解项目的重点。它同时服务两个智能体：
        - 返回给 PPO 的 reward_ppo：近期组合 Sharpe，关注整体组合表现。
        - 写入 info 的 reward_dqn：delta Sharpe，关注候选资产是否有探索价值。

        新的推荐调用方式是 ``step(DualAgentAction(ppo=..., dqn=...))``。
        历史兼容方式 ``step(action_ppo, action_dqn)`` 仍可运行，但不建议在新代码中使用。
        """
        dual_action = self._coerce_dual_action(action, action_dqn)
        action_ppo = dual_action.ppo
        action_dqn = dual_action.dqn
        # 1. PPO 动作 -> existing 权重 + 原始 kappa；最终 kappa 可能由证据条件公式覆盖。
        w_existing, parsed_kappa_value = self._parse_ppo_action(action_ppo)
        sentiment_t = max(self.t - 1, 0)
        decision_date = self.dataset.dates[sentiment_t]
        return_date = self.dataset.dates[self.t]
        # 2. 读取上一期可见的 LLM 情绪，用于状态/奖励扩展。
        existing_sentiment, extended_sentiment = self._get_llm_sentiment_vectors(sentiment_t)
        # 3. 如果启用 LLM，对 PPO 权重做轻微情绪调制；no-LLM 时这一步等价于不变。
        w_existing, scaled_action, modulation = self._apply_llm_weight_modulation(w_existing, existing_sentiment)
        w_existing, existing_weight_cap_diagnostics = self._apply_existing_weight_cap(w_existing)
        scaled_action = w_existing * self.hmax
        # 4. 收集历史窗口收益和当前日收益。
        hist_existing, hist_extended, r_existing_t, r_extended_t = self._collect_historical_returns()
        # 5. DQN 动作是 extended 资产下标，转成 int 便于索引。
        a_star_idx = int(action_dqn)
        llm_prior = self.get_extended_llm_prior(sentiment_t)
        selected_evidence = self._selected_llm_evidence(sentiment_t, a_star_idx)
        kappa_value = self._resolve_kappa_value(parsed_kappa_value, selected_evidence)
        # 6. 用 delta Sharpe 衡量候选资产是否改善组合风险调整收益。
        delta_sr = self._compute_interaction_signal(hist_existing, hist_extended, w_existing, a_star_idx, kappa_value)
        # 默认保持论文核心逻辑；配置 accept_gate 后可加入风险/证据门控。
        accept, accept_diagnostics = self._compute_accept_decision(
            delta_sr,
            hist_existing,
            hist_extended,
            w_existing,
            a_star_idx,
            kappa_value,
            selected_evidence,
        )
        # 7. 根据 accept 构造本期实际组合权重。
        current_w = self._build_current_weight(w_existing, a_star_idx, accept, kappa_value)
        # 8. 用当前日真实收益计算本期组合收益。
        final_return = self._compute_final_return(current_w, r_existing_t, r_extended_t)
        final_return = self._apply_transaction_cost(current_w, final_return)
        self.portfolio_history.append(final_return)
        self.return_window.append(final_return)
        # 9. PPO 奖励关注组合整体 Sharpe；DQN 奖励按 interaction.reward_type 计算并保留审计分解。
        reward_ppo = self._compute_ppo_reward() * self.reward_scaling
        selected_sentiment = float(extended_sentiment[a_star_idx]) if len(extended_sentiment) > a_star_idx else self.llm_neutral_level
        selected_extended_return = float(r_extended_t[a_star_idx]) if len(r_extended_t) > a_star_idx else 0.0
        dqn_reward_audit = self._compute_dqn_reward_audit(
            delta_sr,
            selected_sentiment,
            accept,
            kappa_value,
            selected_extended_return,
        )
        reward_dqn = float(dqn_reward_audit["dqn_reward_scaled"])

        self.t += 1
        next_state_date = self.dataset.dates[self.t]
        # 10. 走到最后一个可交易日期时 episode 结束。
        terminated = self.t >= len(self.dataset.dates) - 1
        info = {
            # info 不直接参与 Gym reward，但用于保存 CSV、分析和调试。
            # date 保持向后兼容，语义是本期收益实际发生的交易日。
            "date": return_date,
            "decision_date": decision_date,
            "return_date": return_date,
            "next_state_date": next_state_date,
            "portfolio_return": final_return,
            "delta_sr": delta_sr,
            "reward_dqn": reward_dqn,
            "dual_rewards": {
                "ppo": float(reward_ppo),
                "dqn": float(reward_dqn),
            },
            "accept": accept,
            "selected_sentiment": selected_sentiment,
            "llm_modulation_mean": float(np.mean(modulation)),
            "llm_scaled_action_sum": float(np.sum(scaled_action)),
            "selected_asset": self.dataset.extended_tics[a_star_idx],
        }
        info.update(self._build_weight_diagnostics(w_existing, current_w, kappa_value, a_star_idx))
        info.update(dqn_reward_audit)
        info.update(existing_weight_cap_diagnostics)
        info.update(selected_evidence)
        info.update(accept_diagnostics)
        if self.llm_enabled and self.llm_dual_view_event_state:
            info.update(self._build_dual_view_diagnostics(sentiment_t, a_star_idx))
        info.update(self._build_llm_prior_diagnostics(llm_prior, a_star_idx))
        return self._get_obs(), reward_ppo, terminated, False, info

    def _build_weight_diagnostics(
        self,
        w_existing: np.ndarray,
        current_w: np.ndarray,
        kappa_value: float,
        a_star_idx: int | None = None,
    ) -> dict[str, float]:
        """Return PPO and realized portfolio weights for audit traces."""
        diagnostics: dict[str, float] = {
            "ppo_kappa": float(kappa_value),
            "kappa_mode": self.kappa_mode,
            "kappa_value": float(kappa_value),
            "ppo_existing_weight_sum": float(np.sum(w_existing)),
            "portfolio_weight_sum": float(np.sum(current_w)),
        }
        if a_star_idx is not None and 0 <= a_star_idx < self.n_extended:
            diagnostics["extended_weight_after_sizing"] = float(current_w[self.n_existing + a_star_idx])
        else:
            diagnostics["extended_weight_after_sizing"] = 0.0
        for idx, ticker in enumerate(self.dataset.existing_tics):
            diagnostics[f"ppo_weight_{ticker}"] = float(w_existing[idx])
            diagnostics[f"portfolio_weight_{ticker}"] = float(current_w[idx])
        offset = self.n_existing
        for idx, ticker in enumerate(self.dataset.extended_tics):
            diagnostics[f"portfolio_weight_{ticker}"] = float(current_w[offset + idx])
        return diagnostics
