
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
from scipy import stats

# 设置中文字体支持 (针对 Windows 环境常用的黑体)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

def analyze_results(results_df, output_dir="results/repro", baselines=None):
    print(f"analyze_results called for {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 转换日期格式（如果存在 date 列）
    has_date = 'date' in results_df.columns
    print(f"Has date: {has_date}")
    if has_date:
        results_df['date'] = pd.to_datetime(results_df['date'])
        x_axis = results_df['date']
    else:
        x_axis = np.arange(len(results_df))

    returns = results_df['portfolio_return'].astype(float)
    sharpe = np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(252)
    cum = returns.cumsum()
    max_drawdown = (cum - cum.cummax()).min()
    annual_return = np.mean(returns) * 252
    annual_vol = np.std(returns) * np.sqrt(252)
    calmar = annual_return / (abs(max_drawdown) + 1e-9)
    
    avg_delta_sr = results_df['delta_sr'].mean()
    success_rate = (results_df['delta_sr'] > 0).mean()
    accept_rate = results_df['accept'].mean()
    asset_contribution = results_df[results_df['accept']]['selected_asset'].value_counts(normalize=True)
    
    baseline_lines = []
    baseline_curves = {}
    if baselines:
        for name, series in baselines.items():
            s = pd.Series(series[:len(returns)], dtype=float)
            bs = np.mean(s) / (np.std(s) + 1e-9) * np.sqrt(252)
            bcum = s.cumsum()
            bmdd = (bcum - bcum.cummax()).min()
            bar = np.mean(s) * 252
            bvol = np.std(s) * np.sqrt(252)
            bcalmar = bar / (abs(bmdd) + 1e-9)
            baseline_lines.append(f"- {name}: Sharpe={bs:.4f}, AnnualReturn={bar:.4%}, Vol={bvol:.4%}, MaxDD={bmdd:.4%}, Calmar={bcalmar:.4f}")
            baseline_curves[name] = bcum

    # 生成报告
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
        *baseline_lines
    ]
    report = "\n".join(report_lines)
    with open(f"{output_dir}/report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

    # 1. 累计收益曲线图
    plt.figure(figsize=(12, 6))
    plt.plot(x_axis, cum, label='FinXplore', linewidth=2)
    for name, bcum in baseline_curves.items():
        plt.plot(x_axis, bcum.values, label=name, linestyle='--', alpha=0.8)
    
    plt.title("累计收益率对比 (Cumulative Returns Comparison)", fontsize=14)
    plt.xlabel("日期 (Date)" if has_date else "交易步数 (Steps)", fontsize=12)
    plt.ylabel("累计收益率 (Cumulative Return)", fontsize=12)
    
    if has_date:
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.gcf().autofmt_xdate() # 自动旋转日期标签

    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.savefig(f"{output_dir}/cumulative_returns_v2.png", bbox_inches='tight')
    plt.close()

    # 2. Delta Sharpe 分布图
    plt.figure(figsize=(10, 6))
    plt.hist(results_df['delta_sr'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', label='盈亏平衡点')
    
    plt.title("ΔSR 分布 (Delta Sharpe Distribution)", fontsize=14)
    plt.xlabel("ΔSR (夏普比率增量)", fontsize=12)
    plt.ylabel("频数 (Frequency)", fontsize=12)
    
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.savefig(f"{output_dir}/delta_sharpe_dist_v2.png", bbox_inches='tight')
    plt.close()


