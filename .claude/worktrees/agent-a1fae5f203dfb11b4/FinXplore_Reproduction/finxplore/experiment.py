"""FinXplore 训练、测试与回测主编排。

阅读建议：初学者先从 ``run_pipeline`` 看完整流程，再回头看每个 helper。
本文件不实现具体 RL 算法，而是把配置、数据、环境、智能体和评估串起来。

代码学习路线：
1. ``load_config`` / ``validate_config``：确认本次实验用哪组参数。
2. ``build_dataset``：把 CSV/下载数据变成 DualUniverseDataset。
3. ``split_dataset_by_date``：严格按训练区间和测试区间切开，避免数据泄露。
4. ``build_agent_system``：把环境交给 FinXploreAgent，里面会创建 PPO 和 DQN。
5. ``train``：在训练区间学习策略。
6. ``evaluate``：在测试区间做 deterministic 回测。
7. ``persist_and_analyze_results``：保存逐步结果、指标报告和图表。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .agents import FinXploreAgent
from .config import PROJECT_ROOT, get_output_dir, load_config, resolve_project_path, validate_config
from .data import FinXploreDataLoader
from .environment import DualUniverseDataset, FinXploreEnv
from .evaluation import analyze_results, compute_baselines
from .result_naming import metrics_filename, split_dir_name


def get_processed_data_dir(config: dict[str, Any], base_dir: Path = PROJECT_ROOT) -> Path:
    """Return the processed-data directory for this experiment."""
    return resolve_project_path(config["system"].get("processed_data_dir", "data/processed"), base_dir=base_dir)


def set_seed(seed: int) -> None:
    """固定随机种子，让复现实验尽量可重复。

    强化学习训练本身包含采样动作、神经网络初始化和 batch 更新等随机性。
    固定 seed 不能保证跨硬件/跨依赖版本完全一致，但能减少同一环境下的波动。
    """
    import random
    import torch

    # Python 标准库随机数，例如 random.shuffle。
    random.seed(seed)
    # NumPy 随机数，例如数据处理或采样中的 np.random。
    np.random.seed(seed)
    # PyTorch CPU/GPU 随机数，影响神经网络初始化和策略采样。
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cudnn 设置为 deterministic 会牺牲一点速度，但更适合论文复现。
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataset(config: dict[str, Any], base_dir: Path = PROJECT_ROOT) -> DualUniverseDataset:
    """根据配置构造“双宇宙”数据集。

    existing universe 是当前投资组合已有资产，extended universe 是候选探索资产。
    如果本地缓存不存在或与配置不匹配，数据加载器会重新下载并加工。

    返回值不是普通 DataFrame，而是 DualUniverseDataset：它会提前对齐日期、
    建立价格/收益率透视表，供环境快速按时间索引访问。
    """
    set_seed(int(config["system"]["seed"]))
    loader = FinXploreDataLoader(config, project_root=base_dir)
    processed_data_dir = get_processed_data_dir(config, base_dir=base_dir)
    # DataLoader 负责“数据从哪里来”，DualUniverseDataset 负责“环境怎么高效使用数据”。
    loader = FinXploreDataLoader(config, project_root=base_dir)
    existing_path = processed_data_dir / "existing_universe.csv"
    extended_path = processed_data_dir / "extended_universe.csv"
    # 这里只做提示；真正是否复用缓存由 FinXploreDataLoader 内部检查缓存签名决定。
    if not existing_path.exists() or not extended_path.exists():
        print("Preprocessed data not found. Rebuilding data cache...")
    existing_df, extended_df = loader.fetch_and_process_data(save_dir=processed_data_dir)
    return DualUniverseDataset(existing_df, extended_df)


def split_dataset_by_date(config: dict[str, Any], dataset: DualUniverseDataset) -> tuple[DualUniverseDataset, DualUniverseDataset]:
    """按配置中的日期区间切分训练集和测试/回测集。

    这里是避免“未来信息泄露”的关键位置：训练智能体只能看 train_start 到
    train_end 的数据；测试/回测只在 test_start 到 test_end 上运行。
    """
    train_start = config["env"]["train_start_date"]
    train_end = config["env"]["train_end_date"]
    test_start = config["env"]["test_start_date"]
    test_end = config["env"]["test_end_date"]
    # 训练集和测试集都要同时切 existing 与 extended，保证两个资产宇宙时间范围一致。
    existing_train = dataset.existing_df[(dataset.existing_df["date"] >= train_start) & (dataset.existing_df["date"] <= train_end)].copy()
    extended_train = dataset.extended_df[(dataset.extended_df["date"] >= train_start) & (dataset.extended_df["date"] <= train_end)].copy()
    existing_test = dataset.existing_df[(dataset.existing_df["date"] >= test_start) & (dataset.existing_df["date"] <= test_end)].copy()
    extended_test = dataset.extended_df[(dataset.extended_df["date"] >= test_start) & (dataset.extended_df["date"] <= test_end)].copy()
    train_dataset = DualUniverseDataset(existing_train, extended_train)
    test_dataset = DualUniverseDataset(existing_test, extended_test)
    # 环境需要足够长的历史窗口来计算协方差和 delta Sharpe。
    min_required = max(int(config["env"]["window_size"]), int(config["interaction"].get("min_window", 60))) + 2
    if len(train_dataset.dates) < min_required:
        raise ValueError(f"Train split too short: {len(train_dataset.dates)} < {min_required}")
    if len(test_dataset.dates) < min_required:
        raise ValueError(f"Test split too short: {len(test_dataset.dates)} < {min_required}")
    return train_dataset, test_dataset


def build_agent_system(config: dict[str, Any], dataset: DualUniverseDataset) -> FinXploreAgent:
    """先构建 Gymnasium 环境，再把 PPO/DQN 双智能体绑定到该环境。"""
    # FinXploreEnv 管市场交互规则；FinXploreAgent 管 PPO/DQN 神经网络和训练循环。
    env = FinXploreEnv(dataset, config)
    return FinXploreAgent(config, env)


def persist_and_analyze_results(results_history, output_dir, file_stem, baselines=None):
    """保存逐步回测结果，并生成报告与图表。

    ``results_history`` 是环境每一步返回的字典列表，里面包含日期、组合收益、
    PPO/DQN 奖励、delta Sharpe、候选资产是否被接纳等字段。
    ``file_stem`` 用来区分 train/test，最终得到中文命名的逐步指标 CSV。
    """
    output_dir = Path(output_dir)
    # parents=True 表示如果 results/xxx/train 这种多级目录不存在，就一次性创建。
    output_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results_history)
    if results_df.empty:
        # 空结果通常表示训练/回测没有有效步数；这里直接返回，避免写空报告。
        return
    # CSV 保存每一步的原始记录，后续重绘、复查和表格分析都依赖它。
    results_df.to_csv(output_dir / metrics_filename(file_stem), index=False, encoding="utf-8-sig")
    # analyze_results 会生成 markdown 报告和两张图。
    analyze_results(results_df, output_dir=output_dir / split_dir_name(file_stem), baselines=baselines)


def run_pipeline(config_path: str = "configs/icaif_paper_no_llm.yaml", base_dir: Path = PROJECT_ROOT) -> None:
    """执行一次完整实验：配置 -> 数据 -> 训练 -> 测试/回测 -> 结果分析。

    你可以把它理解成论文实验的“总控台”。如果将来要改实验流程，
    例如新增 ablation、换评估区间、加入模型保存/加载，通常先从这里找入口。
    """
    # 读入 YAML 后，config 就是所有模块共享的实验参数字典。
    config = load_config(config_path, base_dir=base_dir)
    # 先做最小配置校验，可以尽早暴露缺字段问题。
    validate_config(config)
    set_seed(int(config["system"]["seed"]))

    # 1. 构造完整数据，再按日期切成训练段和测试/回测段。
    # 注意：先构建完整数据是为了统一特征工程和日期对齐；真正训练前仍会按日期切开。
    full_dataset = build_dataset(config, base_dir)
    train_dataset, test_dataset = split_dataset_by_date(config, full_dataset)

    # 2. 在训练环境上训练双智能体。
    # PPO 和 DQN 在同一个环境 step 中协作：PPO 决定已有资产权重，DQN 选择候选资产。
    agent_system = build_agent_system(config, train_dataset)
    # total_episodes 控制训练重复跑多少个 episode；smoke 配置通常设为 1。
    total_episodes = int(config["agent1"].get("total_episodes", 500))
    # train_results 是最后一个 episode 的逐步结果，用于观察训练期表现。
    train_results = agent_system.train(total_episodes)
    output_dir = get_output_dir(config, base_dir=base_dir)

    # 3. 训练结果只截取有效交易步数，并和基线策略一起写入报告。
    # warmup 之前的日期只用于构造历史窗口，不应计入可交易回测结果。
    train_warmup = max(int(config["env"]["window_size"]), int(config["interaction"].get("min_window", 60)))
    # train_steps 防止结果长度超过可交易日期数，也保证至少保留 1 步用于报告。
    train_steps = min(len(train_results), max(1, len(train_dataset.dates) - train_warmup - 1))
    # baselines_train 是等权、动量、反转、MVO 等传统策略，用来和 FinXplore 对比。
    baselines_train = compute_baselines(train_dataset, train_warmup, train_steps, int(config["env"]["window_size"]))
    persist_and_analyze_results(train_results[:train_steps], output_dir, "train", baselines=baselines_train)

    # 4. 测试/回测阶段复用已训练智能体，但重新绑定测试区间环境。
    # 这相当于“训练好的策略拿到未来区间检验”，回测时不再随机探索。
    eval_env = FinXploreEnv(test_dataset, config)
    # bind_environment 不会重建 PPO/DQN 参数，只是把同一套策略接到测试环境。
    agent_system.bind_environment(eval_env)
    warmup = max(int(config["env"]["window_size"]), int(config["interaction"].get("min_window", 60)))
    # 测试步数 = 测试日期数 - warmup - 最后一天边界。
    eval_steps = max(1, len(test_dataset.dates) - warmup - 1)
    # evaluate 使用确定性动作，不再做训练探索。
    eval_results = agent_system.evaluate(total_timesteps=eval_steps)
    baselines_test = compute_baselines(test_dataset, warmup, eval_steps, int(config["env"]["window_size"]))
    persist_and_analyze_results(eval_results, output_dir, "test", baselines=baselines_test)


def main(config_path: str = "configs/icaif_paper_no_llm.yaml") -> None:
    """供 CLI 调用的薄封装。"""
    run_pipeline(config_path=config_path)
