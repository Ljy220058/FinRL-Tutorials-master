# Phase 2.8 Fixed-Kappa 诊断

## 目的

Phase 2.7 发现 `26` 的收益几乎来自 existing 资产集中暴露，而不是 DQN 选择的候选资产。Phase 2.8 固定 `kappa=0.1`，让被接纳的候选资产产生可观测组合权重，用来判断 FiLM 选出来的候选资产是否真的优于 Gated / MLP 对照。

## 总结

FiLM 没有稳定跑赢固定 kappa 对照，应降级为负结果或继续做机制排查。

本轮 Sharpe 最高的是 `MLP-fixed-kappa`，Sharpe=`0.3967`，年化收益=`10.14%`，最大回撤=`-29.81%`。

## 指标表

| run_code | run | sharpe | annual_return | annual_volatility | max_drawdown | calmar | acceptance_rate | avg_ppo_kappa | avg_extended_weight | avg_selected_asset_weight | top_selected_asset | top_selected_share | top_accepted_asset | top_accepted_share | top_avg_weight_asset | top_avg_weight |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | FiLM-fixed-kappa | -0.0871 | -3.33% | 38.18% | -40.34% | -8.24% | 58.56% | 10.00% | 5.86% | 5.86% | XLF | 59.26% | XLF | 59.29% | AAL | 82.34% |
| 31 | Gated-fixed-kappa | -0.2829 | -5.16% | 18.24% | -26.81% | -19.25% | 59.95% | 10.00% | 6.00% | 6.00% | XLE | 70.60% | XLE | 74.13% | ABBV | 65.37% |
| 32 | MLP-fixed-kappa | 0.3967 | 10.14% | 25.57% | -29.81% | 34.02% | 54.63% | 10.00% | 5.46% | 5.46% | QQQ | 53.94% | QQQ | 54.24% | COST | 92.61% |

## 解释规则

- 如果 `30` 同时优于 `31/32`，且 `avg_extended_weight` 明显非零，说明 FiLM 的候选资产选择有诊断价值。
- 如果 `30` 收益高但 `avg_extended_weight` 仍接近 0，说明收益仍可能来自 PPO existing 侧，不应声称候选发现有效。
- 如果 `31/32` 优于 `30`，说明 FiLM 结构没有比简单 coverage gate 或参数匹配 MLP 提供额外贡献。

## 生成文件

- `docs\experiment_logs\phase2_8_fixed_kappa_summary.csv`
- `docs\experiment_logs\phase2_8_fixed_kappa_asset_distribution.csv`
