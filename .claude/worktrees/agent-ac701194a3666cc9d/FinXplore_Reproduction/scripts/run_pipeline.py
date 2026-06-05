
"""
FinXplore 核心运行流水线 (Run Pipeline)
--------------------------------------
负责串联整个强化学习量化交易实验的生命周期，包括：
1. 配置加载与数据初始化
2. 训练集与测试集的日期切分
3. 强化学习环境(Env)与智能体(Agent)的初始化
4. 模型训练与结果保存
5. 基准策略(Baselines)对比计算
6. 样本外回测(Backtest Evaluation)与结果分析
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
import torch
import random

# 将项目根目录加入路径，便于导入模块 src.env 和 src.models 等
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.env import FinXploreEnv, DualUniverseDataset
from src.models import FinXploreAgent
from scripts.analyze_results import analyze_results


def set_seed(seed):
    """
    设置全局随机种子，保证强化学习训练过程和实验结果的可复现性。
    包括 Python自带的random、NumPy以及PyTorch的CPU/GPU随机种子。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(path="configs/baseline.yaml"):
    """
    读取并加载 YAML 格式的配置文件。
    """
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def resolve_base_dir():
    """
    解析并返回当前项目的根目录绝对路径。
    """
    return os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

def resolve_config_path(base_dir, config_path):
    """
    根据项目根目录和相对路径，解析出配置文件的绝对路径。
    """
    return os.path.join(base_dir, config_path)

def build_dataset(config, base_dir):
    """
    构建双宇宙数据集 (DualUniverseDataset)，包含基础股票池和扩展股票池。
    
    1. 根据配置设定随机种子。
    2. 读取已预处理的 existing_universe.csv 和 extended_universe.csv。
    3. 如果启用了 LLM（大语言模型）情感特征，则检查对应的情感列是否存在。
    4. 返回时间索引对齐后的双宇宙数据集。
    """
    set_seed(config['system']['seed'])
    save_dir = os.path.join(base_dir, "data/processed")
    existing_path = os.path.join(save_dir, "existing_universe.csv")
    extended_path = os.path.join(save_dir, "extended_universe.csv")
    
    if not os.path.exists(existing_path) or not os.path.exists(extended_path):
        raise FileNotFoundError(
            "Preprocessed data not found. Please run scripts/prepare_policy_sentiment.py first."
        )
    print("Loading preprocessed datasets...")
    existing_df = pd.read_csv(existing_path)
    extended_df = pd.read_csv(extended_path)
    
    # 清理可能存在的列名空格
    existing_df.columns = existing_df.columns.str.strip()
    extended_df.columns = extended_df.columns.str.strip()
    
    llm_cfg = config.get("llm", {})
    if bool(llm_cfg.get("enabled", False)):
        sentiment_col = llm_cfg.get("sentiment_col", "llm_sentiment")
        if sentiment_col not in existing_df.columns or sentiment_col not in extended_df.columns:
            raise ValueError(
                f"Missing sentiment column '{sentiment_col}'. Please rerun scripts/prepare_policy_sentiment.py."
            )
    print("Aligning Time Indices...")
    return DualUniverseDataset(existing_df, extended_df)

def split_dataset_by_date(config, dataset):
    """
    根据配置文件中的起止日期，将完整数据集切分为训练集和测试集。
    同时验证切分后的数据集长度是否满足窗口(window_size)的最小要求。
    """
    train_start = config['env']['train_start_date']
    train_end = config['env']['train_end_date']
    test_start = config['env']['test_start_date']
    test_end = config['env']['test_end_date']
    
    # 根据日期切分基础股票池和扩展股票池
    existing_train = dataset.existing_df[(dataset.existing_df['date'] >= train_start) & (dataset.existing_df['date'] <= train_end)].copy()
    extended_train = dataset.extended_df[(dataset.extended_df['date'] >= train_start) & (dataset.extended_df['date'] <= train_end)].copy()
    existing_test = dataset.existing_df[(dataset.existing_df['date'] >= test_start) & (dataset.existing_df['date'] <= test_end)].copy()
    extended_test = dataset.extended_df[(dataset.extended_df['date'] >= test_start) & (dataset.extended_df['date'] <= test_end)].copy()
    
    train_dataset = DualUniverseDataset(existing_train, extended_train)
    test_dataset = DualUniverseDataset(existing_test, extended_test)
    
    # 计算运行环境所需的最小时间步长度
    min_required = max(config['env']['window_size'], config['interaction'].get('min_window', 60)) + 2
    if len(train_dataset.dates) < min_required:
        raise ValueError(f"Train split too short: {len(train_dataset.dates)} < {min_required}")
    if len(test_dataset.dates) < min_required:
        raise ValueError(f"Test split too short: {len(test_dataset.dates)} < {min_required}")
        
    return train_dataset, test_dataset

def build_agent_system(config, dataset):
    """
    初始化强化学习环境 (FinXploreEnv) 以及对应的智能体 (FinXploreAgent)。
    """
    print("Initializing Environment...")
    env = FinXploreEnv(dataset, config)
    print("Initializing Agents...")
    return FinXploreAgent(config, env)

def persist_and_analyze_results(results_history, output_dir, file_stem, baselines=None):
    """
    持久化保存运行结果（导出为 CSV），并调用 analyze_results 生成相关的图表分析。
    """
    os.makedirs(output_dir, exist_ok=True)
    print("Training/Rollout complete. Analyzing results...")
    
    results_df = pd.DataFrame(results_history)
    if results_df.empty:
        print("No training records captured. Skip plotting.")
        return
        
    metrics_path = os.path.join(output_dir, f"{file_stem}_metrics.csv")
    results_df.to_csv(metrics_path, index=False)
    
    section_output_dir = os.path.join(output_dir, file_stem)
    analyze_results(results_df, output_dir=section_output_dir, baselines=baselines)

def compute_baselines(dataset, warmup, steps, window_size):
    """
    计算四种传统量化基准策略的每日收益，用于和强化学习 Agent 的表现做对比：
    1. EqualWeight (等权): 所有股票均分资金
    2. FollowWinner (动量): 全仓买入前一天涨幅最高的股票
    3. FollowLoser (反转): 全仓买入前一天跌幅最大的股票
    4. MVO (均值方差优化): 使用历史协方差矩阵做马科维茨优化
    """
    ew = []
    fw = []
    fl = []
    mvo = []
    
    # 预先获取收益率矩阵以加速计算
    existing_returns = dataset.existing_return_pivot.values # (T, N)
    
    for t in range(warmup, min(len(dataset.dates) - 1, warmup + steps)):
        # 获取昨日与今日的收益率
        prev_r = existing_returns[t-1]
        cur_r = existing_returns[t]
        
        # 1. EqualWeight (等权)
        ew.append(float(np.mean(cur_r)))
        
        # 2 & 3. FollowWinner / FollowLoser
        wi = int(np.argmax(prev_r))
        li = int(np.argmin(prev_r))
        fw.append(float(cur_r[wi]))
        fl.append(float(cur_r[li]))
        
        # 4. MVO (Mean-Variance Optimization)
        start_w = max(0, t - window_size)
        R = existing_returns[start_w:t]
        mu = R.mean(axis=0)
        
        if R.shape[0] < 2:
            w = np.ones_like(mu) / len(mu)
        else:
            Sigma = np.cov(R, rowvar=False) + 1e-9 * np.eye(R.shape[1])
            inv = np.linalg.pinv(Sigma)
            w = inv.dot(mu)
            w[w < 0] = 0.0
            s = w.sum()
            w = (w / s) if s > 1e-12 else (np.ones_like(mu) / len(mu))
        mvo.append(float(cur_r.dot(w)))
        
    return {"EqualWeight": ew, "FollowWinner": fw, "FollowLoser": fl, "MVO": mvo}

def run_pipeline(config_path="configs/baseline.yaml"):
    """
    主流程控制函数，执行完整的实验 Pipeline：
    """
    with open("debug_log.txt", "w") as f:
        f.write(f"Starting pipeline with config: {config_path}\n")
    
    base_dir = resolve_base_dir()
    config = load_config(resolve_config_path(base_dir, config_path))
    
    # 数据加载与切分
    full_dataset = build_dataset(config, base_dir)
    train_dataset, test_dataset = split_dataset_by_date(config, full_dataset)
    
    # ----- 训练阶段 (Training) -----
    agent_system = build_agent_system(config, train_dataset)
    total_episodes = config['agent1'].get('total_episodes', 500)
    print(f"Starting Training for {total_episodes} episodes...")
    results_history = agent_system.train(total_episodes)
    
    # 训练结果处理与分析
    output_dir = os.path.join(base_dir, config['system']['output_dir'])
    train_warmup = max(config['env']['window_size'], config['interaction'].get('min_window', 60))
    train_steps = min(len(results_history), max(1, len(train_dataset.dates) - train_warmup - 1))
    
    baselines_train = compute_baselines(train_dataset, train_warmup, train_steps, config['env']['window_size'])
    persist_and_analyze_results(results_history[:train_steps], output_dir, "train", baselines=baselines_train)
    
    # ----- 测试阶段 (Backtest Evaluation) -----
    print("Starting Backtest Evaluation...")
    eval_env = FinXploreEnv(test_dataset, config)
    # 将训练好的模型权重/策略直接绑定到测试环境上
    agent_system.bind_environment(eval_env)
    
    warmup = max(config['env']['window_size'], config['interaction'].get('min_window', 60))
    eval_steps = max(1, len(test_dataset.dates) - warmup - 1)
    eval_results = agent_system.evaluate(total_timesteps=eval_steps)
    
    # 测试结果处理与分析
    baselines_test = compute_baselines(test_dataset, warmup, eval_steps, config['env']['window_size'])
    persist_and_analyze_results(eval_results, output_dir, "test", baselines=baselines_test)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    args = parser.parse_args()
    
    run_pipeline(args.config)
