# Phase 2.9 收益归因审计

## 目的

本审计只读取已有结果，不训练新模型。目标是判断 09、23、25、26、30、31、32 的测试收益来自 DQN 候选资产发现，还是来自 PPO existing 侧集中持仓或 QQQ / COST beta。

## 结论

当前强结果没有通过 candidate-discovery 归因门槛；继续堆 FiLM / encoder 的证据不足。

本轮 Sharpe 最高的实验是 `coverage-gated`，Sharpe=`1.0997`。但归因标签为 `existing_concentration`，原因是：performance is dominated by existing-asset exposure。

在 7 个被审计实验中，`existing_concentration` 标签数量为 7，`candidate_discovery` 标签数量为 0。

## 总表

| run_code | run | sharpe | annual_return | max_drawdown | avg_extended_weight | existing_contribution | extended_contribution | top_avg_weight_asset | top_avg_weight | corr_cost | corr_qqq | attribution_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 09 | score-only | -0.0675 | -2.29% | -38.86% | 0.00% | -3.30% | 0.00% | NKE | 96.51% | 0.5034 | 0.6694 | existing_concentration |
| 23 | coverage-gated | 1.0997 | 31.18% | -34.21% | 0.00% | 54.15% | -0.00% | GE | 95.20% | 0.3989 | 0.5948 | existing_concentration |
| 25 | coverage-film | -0.0650 | -2.23% | -40.09% | 0.00% | -3.22% | 0.00% | NKE | 97.00% | 0.5053 | 0.6771 | existing_concentration |
| 26 | film-dqn-only | 0.4531 | 11.86% | -31.30% | 0.00% | 20.81% | 0.00% | COST | 98.65% | 0.9998 | 0.6553 | existing_concentration |
| 30 | film-fixed-kappa | -0.0871 | -3.33% | -40.34% | 5.86% | -3.38% | 0.95% | AAL | 82.34% | 0.3877 | 0.6213 | existing_concentration |
| 31 | gated-fixed-kappa | -0.2829 | -5.16% | -26.81% | 6.00% | -3.55% | -0.92% | ABBV | 65.37% | 0.4317 | 0.5037 | existing_concentration |
| 32 | mlp-fixed-kappa | 0.3967 | 10.14% | -29.81% | 5.46% | 18.98% | 0.72% | COST | 92.61% | 0.9967 | 0.6688 | existing_concentration |
| BH_COST | COST-buy-and-hold | 0.4535 | 11.95% | -31.51% | 0.00% | 20.49% | 0.00% | COST | 100.00% | 1.0000 | 0.6546 | benchmark |
| BH_QQQ | QQQ-buy-and-hold | 0.3286 | 8.38% | -29.57% | 100.00% | 0.00% | 14.37% | QQQ | 100.00% | 0.6546 | 1.0000 | benchmark |

## 每个实验贡献最高的资产

| run | asset | asset_group | sum_contribution | avg_weight |
| --- | --- | --- | --- | --- |
| score-only | KO | existing | 0.01% | 3.38% |
| score-only | ABBV | existing | 0.01% | 0.08% |
| score-only | MRK | existing | 0.01% | 0.02% |
| coverage-gated | GE | existing | 52.57% | 95.20% |
| coverage-gated | COST | existing | 1.43% | 4.46% |
| coverage-gated | T | existing | 0.06% | 0.10% |
| coverage-film | MRK | existing | 0.25% | 0.55% |
| coverage-film | INTC | existing | 0.12% | 2.08% |
| coverage-film | GE | existing | 0.07% | 0.12% |
| film-dqn-only | COST | existing | 20.19% | 98.65% |
| film-dqn-only | KO | existing | 0.31% | 0.83% |
| film-dqn-only | ABBV | existing | 0.16% | 0.18% |
| film-fixed-kappa | XLF | extended | 0.71% | 3.47% |
| film-fixed-kappa | QQQ | extended | 0.61% | 0.90% |
| film-fixed-kappa | V | existing | 0.34% | 0.69% |
| gated-fixed-kappa | XLF | extended | 0.21% | 0.44% |
| gated-fixed-kappa | XLE | extended | 0.12% | 4.44% |
| gated-fixed-kappa | V | existing | 0.00% | 0.01% |
| mlp-fixed-kappa | COST | existing | 17.99% | 92.61% |
| mlp-fixed-kappa | QQQ | extended | 1.58% | 2.96% |
| mlp-fixed-kappa | CVX | existing | 0.82% | 1.67% |

## 解释

- `existing_contribution` 和 `extended_contribution` 是用逐日组合权重乘以当日资产收益得到的近似贡献；与 `portfolio_return` 的差额主要来自交易成本、权重时点差异和数值残差。
- 如果某个实验 Sharpe 较高但 `top_avg_weight_asset` 高度集中，且 `corr_cost` 很高，应解释为 existing 侧集中暴露，而不是 LLM / encoder 候选发现。
- 如果 extended contribution 明显为正且超过 existing contribution，同时不过度依赖 COST / QQQ 相关性，才可以进入 candidate-discovery 后续验证。

## 生成文件

- `docs\experiment_logs\phase2_9_attribution_summary.csv`
- `docs\experiment_logs\phase2_9_asset_contribution.csv`
- `docs\experiment_logs\phase2_9_key_day_attribution.csv`
