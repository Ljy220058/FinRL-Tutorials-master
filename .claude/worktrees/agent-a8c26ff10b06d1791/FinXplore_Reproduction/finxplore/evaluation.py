"""FinXplore 实验评估、报告与图表工具。

训练和回测都会产生逐日收益记录，本文件把这些记录转换成常见金融指标、
FinXplore 特有指标和可视化图表。

输入通常是 ``train_metrics.csv`` 或 ``test_metrics.csv`` 对应的 DataFrame。
核心列包括：
- ``portfolio_return``：本期组合收益。
- ``delta_sr``：接纳候选资产前后的 Sharpe 改善。
- ``accept``：候选资产是否被纳入组合。
- ``selected_asset``：DQN 本期选择的扩展资产。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .result_naming import analysis_filename


plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def _wealth_curve(returns: pd.Series) -> pd.Series:
    """把日收益序列转换成标准复利净值曲线。"""
    return (1.0 + returns.astype(float)).cumprod()


def _max_drawdown_from_wealth(wealth: pd.Series) -> float:
    """基于净值曲线计算最大回撤，返回非正数。"""
    if wealth.empty:
        return 0.0
    drawdown = wealth / (wealth.cummax() + 1e-12) - 1.0
    return float(drawdown.min())


def compute_baselines(dataset, warmup: int, steps: int, window_size: int) -> dict[str, list[float]]:
    """计算用于对比的传统基线策略。

    EqualWeight 是等权组合；FollowWinner/FollowLoser 是简单动量/反转基线；
    MVO 是均值-方差优化基线，用来和 FinXplore 的组合收益做横向比较。

    这些基线只用 existing universe，不使用 DQN 发现的新资产。
    因此它们提供的是“如果不做 FinXplore 探索，传统策略表现如何”的参照。
    """
    existing_returns = dataset.existing_return_pivot.values
    ew, fw, fl, mvo = [], [], [], []
    for t in range(warmup, min(len(dataset.dates) - 1, warmup + steps)):
        prev_r = existing_returns[t - 1]
        cur_r = existing_returns[t]
        # 等权：不依赖模型，每个已有资产权重相同。
        ew.append(float(np.mean(cur_r)))
        wi = int(np.argmax(prev_r))
        li = int(np.argmin(prev_r))
        # FollowWinner/FollowLoser 分别买上一期赢家/输家，提供极简动量和反转参照。
        fw.append(float(cur_r[wi]))
        fl.append(float(cur_r[li]))
        start_w = max(0, t - window_size)
        R = existing_returns[start_w:t]
        mu = R.mean(axis=0)
        if R.shape[0] < 2:
            w = np.ones_like(mu) / len(mu)
        else:
            # MVO 用滚动窗口估计均值和协方差，只保留非负权重并归一化。
            Sigma = np.cov(R, rowvar=False) + 1e-9 * np.eye(R.shape[1])
            inv = np.linalg.pinv(Sigma)
            w = inv.dot(mu)
            w[w < 0] = 0.0
            s = w.sum()
            w = (w / s) if s > 1e-12 else (np.ones_like(mu) / len(mu))
        mvo.append(float(cur_r.dot(w)))
    return {"EqualWeight": ew, "FollowWinner": fw, "FollowLoser": fl, "MVO": mvo}


def analyze_results(results_df: pd.DataFrame, output_dir: str | Path = "results/repro", baselines: dict[str, list[float]] | None = None) -> str:
    """生成指标报告和两张核心图：累计收益、delta Sharpe 分布。

    输出文件：
    - ``指标报告.md``：文本指标摘要。
    - ``累计收益对比图.png``：FinXplore 与基线的累计收益对比。
    - ``边际夏普改善分布图.png``：候选资产带来 Sharpe 改善的分布。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    has_date = "date" in results_df.columns
    if has_date:
        results_df = results_df.copy()
        results_df["date"] = pd.to_datetime(results_df["date"])
        x_axis = results_df["date"]
    else:
        x_axis = np.arange(len(results_df))

    returns = results_df["portfolio_return"].astype(float)
    # 标准金融回测指标：Sharpe、年化收益、年化波动、最大回撤和 Calmar。
    # 这里的 returns 是日频收益，因此年化时使用 252 个交易日。
    sharpe = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)
    wealth = _wealth_curve(returns)
    cumulative_return = wealth - 1.0
    max_drawdown = _max_drawdown_from_wealth(wealth)
    annual_return = np.mean(returns) * 252
    annual_vol = np.std(returns) * np.sqrt(252)
    calmar = annual_return / (abs(max_drawdown) + 1e-9)

    # FinXplore 特有指标：探索资产带来的 Sharpe 改善，以及候选资产接纳比例。
    # success_rate 和 accept_rate 当前都基于 delta_sr > 0 的规则，因此通常一致。
    avg_delta_sr = results_df["delta_sr"].mean()
    success_rate = (results_df["delta_sr"] > 0).mean()
    accept_rate = results_df["accept"].mean()
    asset_contribution = results_df[results_df["accept"]]["selected_asset"].value_counts(normalize=True)

    baseline_lines = []
    baseline_curves = {}
    if baselines:
        for name, series in baselines.items():
            s = pd.Series(series[: len(returns)], dtype=float)
            # 每个基线使用同一套指标，保证报告里可以直接横向比较。
            bs = np.mean(s) / (np.std(s) + 1e-9) * np.sqrt(252)
            bwealth = _wealth_curve(s)
            bcum = bwealth - 1.0
            bmdd = _max_drawdown_from_wealth(bwealth)
            bar = np.mean(s) * 252
            bvol = np.std(s) * np.sqrt(252)
            bcalmar = bar / (abs(bmdd) + 1e-9)
            baseline_lines.append(
                f"- {name}: Sharpe={bs:.4f}, AnnualReturn={bar:.4%}, Vol={bvol:.4%}, MaxDD={bmdd:.4%}, Calmar={bcalmar:.4f}"
            )
            baseline_curves[name] = bcum

    report_lines = [
        "# FinXplore Reproduction Report",
        "",
        "## Standard Metrics",
        f"- Sharpe Ratio: {sharpe:.4f}",
        f"- Annual Return: {annual_return:.4%}",
        f"- Annual Volatility: {annual_vol:.4%}",
        f"- Max Drawdown: {max_drawdown:.4%}",
        f"- Calmar Ratio: {calmar:.4f}",
        "",
        "## FinXplore Specifics",
        f"- Avg Delta Sharpe: {avg_delta_sr:.4f}",
        f"- Exploration Success Rate (ΔSR > 0): {success_rate:.2%}",
        f"- Acceptance Rate: {accept_rate:.2%}",
        "",
        "## Top Explored Assets",
        asset_contribution.head().to_string(),
        "",
        "## Baseline Comparison" if baselines else "## Baseline Comparison\n- None",
        *baseline_lines,
    ]
    report = "\n".join(report_lines)
    (output_dir / analysis_filename("report")).write_text(report, encoding="utf-8")

    # 图 1：累计收益曲线，展示 FinXplore 与传统基线的时间序列表现。
    plt.figure(figsize=(12, 6))
    plt.plot(x_axis, cumulative_return, label="FinXplore", linewidth=2)
    for name, bcum in baseline_curves.items():
        plt.plot(x_axis, bcum.values, label=name, linestyle="--", alpha=0.8)
    plt.title("Cumulative Return Comparison", fontsize=14)
    plt.xlabel("Date" if has_date else "Step", fontsize=12)
    plt.ylabel("Cumulative Return", fontsize=12)
    if has_date:
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.gcf().autofmt_xdate()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.savefig(output_dir / analysis_filename("cumulative_returns"), bbox_inches="tight")
    plt.close()

    # 图 2：delta Sharpe 分布，观察探索资产是否经常带来正向风险调整收益。
    plt.figure(figsize=(10, 6))
    plt.hist(results_df["delta_sr"], bins=50, color="skyblue", edgecolor="black", alpha=0.7)
    plt.axvline(x=0, color="red", linestyle="--", label="Break-even")
    plt.title("Delta Sharpe Distribution", fontsize=14)
    plt.xlabel("Delta Sharpe", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.savefig(output_dir / analysis_filename("delta_sharpe"), bbox_inches="tight")
    plt.close()
    return report
