# Phase 2.7 机制审计：FiLM DQN-only

## 审计范围

本审计只读取 Phase 2.6 已完成实验的测试集逐步指标，不重新训练模型，也不修改 `results/` 结果目录。对比对象如下：

- `26`：FiLM-DQN-only 主路线。
- `27`：coverage-gated DQN-only 对照。
- `28`：参数匹配 MLP DQN-only 对照。
- `29`：原始结构化 state DQN-only 对照。

## 主结论

DQN-only 协议修复在数值上有效：`26` 的 Sharpe 为 `0.4531`，高于 `27` 的 `0.3374`、`28` 的 `0.0844` 和 `29` 的 `-0.6607`。由于参数匹配 MLP 的 `28` 仍然较弱，这个提升不是简单由参数量解释。

但是机制审计改变了这个结果的解释：`26` 的扩展资产实际仓位几乎为 0。平均 extended weight 为 `0.00%`，最大 extended weight 为 `0.00%`，平均 `ppo_kappa` 为 `0.00%`。与此同时，`26` 最大的 existing 平均仓位是 `COST`，平均权重达到 `98.65%`。

因此，当前 `26` 不能作为“FiLM 改善候选资产发现”的强证据。更准确的表述是：在 DQN-only FiLM 协议下，策略最终主要表现为 PPO 对 existing 资产 COST 的集中配置。

## 总览表

|   run_code | run                     |   sharpe | annual_return   | annual_volatility   | max_drawdown   |   calmar | acceptance_rate   | avg_ppo_kappa   | avg_extended_weight   | max_extended_weight   | top_selected_asset   | top_selected_share   | top_avg_weight_asset   | top_avg_weight   | avg_hhi   |
|-----------:|:------------------------|---------:|:----------------|:--------------------|:---------------|---------:|:------------------|:----------------|:----------------------|:----------------------|:---------------------|:---------------------|:-----------------------|:-----------------|:----------|
|         26 | FiLM-DQN-only           |   0.4531 | 11.86%          | 26.19%              | -31.30%        |   0.379  | 9.72%             | 0.00%           | 0.00%                 | 0.00%                 | QQQ                  | 71.99%               | COST                   | 98.65%           | 97.42%    |
|         27 | Gated-DQN-only          |   0.3374 | 8.47%           | 25.10%              | -29.93%        |   0.283  | 46.30%            | 0.15%           | 0.07%                 | 0.71%                 | GLD                  | 52.31%               | COST                   | 88.38%           | 79.82%    |
|         28 | MLP-DQN-only            |   0.0844 | 2.11%           | 24.98%              | -23.40%        |   0.0901 | 50.69%            | 0.00%           | 0.00%                 | 0.05%                 | XLE                  | 58.56%               | SBUX                   | 54.88%           | 37.32%    |
|         29 | Raw-structured-DQN-only |  -0.6607 | -22.99%         | 34.80%              | -46.68%        |  -0.4925 | 51.39%            | 23.93%          | 12.45%                | 32.55%                | XLF                  | 88.19%               | PYPL                   | 67.61%           | 56.14%    |

## COST 集中度检查

`26` 与 COST 暴露高度一致。其平均权重最高的资产是 `COST`，平均组合权重为 `98.65%`。`26` 与 COST buy-and-hold 的日收益相关性为 `0.9998`，日收益平均绝对差仅 `0.01%`。

同一测试期内，COST buy-and-hold 的 Sharpe 为 `0.4535`，年化收益为 `11.95%`，最大回撤为 `-31.51%`。

这意味着，在观察到非零且有意义的候选资产配置前，不能把 `26` 的收益归因于 LLM/FiLM 驱动的 extended candidate 发现。

## 选择机制

`26` 比对照更“挑”：接纳率为 `9.72%`，而 `27` 为 `46.30%`，`28` 为 `50.69%`，`29` 为 `51.39%`。这说明 FiLM 确实改变了 DQN 的候选资产过滤行为，但该行为目前几乎没有进入实际组合权重。

`26` 的 Top selected assets：

| asset   | share   |
|:--------|:--------|
| QQQ     | 71.99%  |
| XLF     | 18.75%  |
| USO     | 8.10%   |
| XLE     | 1.16%   |

`26` 的 Top accepted assets：

| asset   | share   |
|:--------|:--------|
| QQQ     | 59.52%  |
| XLF     | 21.43%  |
| USO     | 14.29%  |
| XLE     | 4.76%   |

## Evidence Quality

`26` 的 selected evidence quality 均值为 `28.40%`，accepted evidence quality 均值为 `30.45%`。accepted no-news rate 为 `2.38%`。

这些字段对理解 DQN 选择有用，但由于 `ppo_kappa` 接近 0，它们目前对真实组合收益几乎没有直接影响。

## 收益集中度

`26` 中，收益最高的 5 个正 log-return 日贡献了正收益的 `11.14%`，前 10 个正收益日贡献 `18.87%`。最大回撤窗口为 `2022-04-07` 到 `2022-05-20`。

这说明当前结果不是单纯靠极少数收益日撑起来，但最大回撤仍然较大，需要继续检查风险暴露。

## 解释

Phase 2.6 比 Phase 2.5 更干净，因为 `include_existing_state=false` 时 PPO 不再被 event encoder 意外改写。在这个修复后的协议下，FiLM 确实改变了 DQN 的候选资产选择，但 PPO 把 `kappa` 学到接近 0，导致 DQN 选择几乎不会变成实际 portfolio weight。

剩余问题比“多 seed 稳不稳定”更根本：当前架构允许 PPO 基本忽略 DQN 的候选资产加入。这会阻断“FiLM 改善机会发现”的论文主张。

## 下一步建议

暂时不要直接跑 multi-seed。应先修复或诊断 action channel，让被选中的候选资产产生可测的组合影响。下一步实验应从以下三者中选一个：

- 对 `26`、`27`、`28` 做 fixed-kappa evaluation，测试“候选资产被强制进入组合时，FiLM 选择是否真的有价值”。
- 做 minimum-kappa 或 candidate-weight floor 诊断，但必须明确标记为诊断实验，不作为最终策略。
- 做 DQN contribution replay analysis，在 accepted candidate weight 下重算收益。

只有当 candidate allocation 出现非平凡实际权重后，才值得跑 multi-seed confirmation。

## 生成文件

- `docs\experiment_logs\phase2_7_mechanism_summary.csv`
- `docs\experiment_logs\phase2_7_asset_selection_distribution.csv`
- `docs\experiment_logs\phase2_7_average_portfolio_weights.csv`
- `docs\experiment_logs\phase2_7_top_return_days.csv`
- `docs\experiment_logs\phase2_7_film_excess_return_days.csv`
