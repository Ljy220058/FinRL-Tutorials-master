# Phase 3.0 Action-Channel Concentration Audit

## 目的

本审计只读取 33-36 的已完成测试结果，检查 `max_existing_weight=0.35` 后，PPO existing 侧单资产集中暴露是否被压住，以及 LLM / encoder 候选资产是否真正贡献收益。

## 结论

当前 capped action-channel 结果尚未通过 candidate-discovery 门槛。

跑赢 no-LLM capped baseline 的路线：score-only-action-cap, mlp-action-cap。

至少一个 34 系列负控不低于真实 score-only capped 路线：score-cap-shuffle-date, score-cap-shuffle-ticker, score-cap-random-score。

本轮 Sharpe 最高的是 `score-cap-shuffle-date`，Sharpe=`0.4427`，归因标签为 `existing_concentration`，原因是：performance is still dominated by existing-asset exposure。

## 汇总表

| run_code | run | sharpe | annual_return | max_drawdown | avg_extended_weight | existing_contribution | extended_contribution | top_avg_weight_asset | top_avg_weight | cap_active_rate | max_existing_after_cap | corr_cost | corr_qqq | attribution_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | no-llm-action-cap | 0.2342 | 4.38% | -18.25% | 5.23% | 12.30% | 0.41% | SBUX | 33.17% | 100.00% | 35.00% | 0.4758 | 0.6725 | existing_concentration |
| 34 | score-only-action-cap | 0.3086 | 5.47% | -14.35% | 4.72% | 14.31% | 0.14% | GS | 33.35% | 100.00% | 35.00% | 0.7009 | 0.7596 | existing_concentration |
| 34a | score-cap-shuffle-date | 0.4427 | 7.95% | -14.37% | 4.93% | 13.64% | 4.00% | GS | 33.27% | 100.00% | 35.00% | 0.7158 | 0.7871 | existing_concentration |
| 34b | score-cap-shuffle-ticker | 0.3273 | 5.86% | -14.67% | 5.39% | 14.56% | -0.09% | GS | 33.11% | 100.00% | 35.00% | 0.7135 | 0.7816 | existing_concentration |
| 34c | score-cap-random-score | 0.3172 | 5.66% | -15.58% | 4.17% | 14.14% | 0.69% | GS | 33.54% | 100.00% | 35.00% | 0.7126 | 0.7711 | existing_concentration |
| 35 | coverage-gated-action-cap | 0.2317 | 4.67% | -25.42% | 4.56% | 15.23% | -2.06% | INTC | 31.80% | 96.99% | 35.00% | 0.5541 | 0.7634 | existing_concentration |
| 36 | mlp-action-cap | 0.3329 | 9.02% | -30.16% | 4.38% | 20.67% | -0.64% | COST | 33.47% | 100.00% | 35.00% | 0.7058 | 0.8497 | existing_concentration |
| BH_COST | COST-buy-and-hold | 0.4535 | 11.95% | -31.51% | 0.00% | 20.49% | 0.00% | COST | 100.00% |  |  | 1.0000 | 0.6546 | benchmark |
| BH_QQQ | QQQ-buy-and-hold | 0.3286 | 8.38% | -29.57% | 100.00% | 0.00% | 14.37% | QQQ | 100.00% |  |  | 0.6546 | 1.0000 | benchmark |

## 每个实验贡献最高的资产

| run | asset | asset_group | sum_contribution | avg_weight |
| --- | --- | --- | --- | --- |
| no-llm-action-cap | GS | existing | 6.71% | 18.97% |
| no-llm-action-cap | SBUX | existing | 6.62% | 33.17% |
| no-llm-action-cap | MRK | existing | 3.13% | 10.44% |
| score-only-action-cap | MRK | existing | 6.64% | 20.59% |
| score-only-action-cap | GS | existing | 6.55% | 33.35% |
| score-only-action-cap | COST | existing | 6.33% | 23.97% |
| score-cap-shuffle-date | MRK | existing | 7.47% | 20.59% |
| score-cap-shuffle-date | COST | existing | 6.05% | 23.86% |
| score-cap-shuffle-date | GS | existing | 5.76% | 33.27% |
| score-cap-shuffle-ticker | MRK | existing | 7.37% | 20.48% |
| score-cap-shuffle-ticker | GS | existing | 6.59% | 33.11% |
| score-cap-shuffle-ticker | COST | existing | 6.28% | 23.75% |
| score-cap-random-score | MRK | existing | 7.41% | 20.74% |
| score-cap-random-score | COST | existing | 6.14% | 24.09% |
| score-cap-random-score | GS | existing | 5.72% | 33.54% |
| coverage-gated-action-cap | MRK | existing | 8.73% | 30.23% |
| coverage-gated-action-cap | INTC | existing | 5.32% | 31.80% |
| coverage-gated-action-cap | NKE | existing | 0.65% | 21.55% |
| mlp-action-cap | AMD | existing | 13.87% | 23.76% |
| mlp-action-cap | COST | existing | 7.56% | 33.47% |
| mlp-action-cap | XLE | extended | 1.24% | 0.30% |

## 判读规则

- 如果 `top_avg_weight` 仍高于 60%，或与 COST 高度相关，则仍判为 `existing_concentration`。
- 如果 `extended_contribution > 0` 且超过 existing 贡献，同时不依赖单一 existing 暴露，才判为 `candidate_discovery`。
- 如果 QQQ 相关性很高但 extended 贡献为正，则先判为 `market_beta`，不能直接声称候选发现。

## 生成文件

- `docs\experiment_logs\phase3_0_action_channel_summary.csv`
- `docs\experiment_logs\phase3_0_action_channel_asset_contribution.csv`
- `docs\experiment_logs\phase3_0_action_channel_audit.md`
