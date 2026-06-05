# Phase 5/6 Dual-view Event-state Audit

## 目的

本审计只比较 capped action-channel 协议下的 33/34/35/36/37/38/39/40，避免把未 cap 的旧 encoder 结果混入双视图结论。

## 结论

37 未超过 no-LLM capped baseline; 37 未同时高于 34/35/36 同协议对照; 负控不低于 37：dual-view-shuffle-date, dual-view-shuffle-ticker, dual-view-random-score; 没有实验通过 candidate_discovery 归因门槛。

本轮 Sharpe 最高的是 `dual-view-random-score`，Sharpe=`0.4239`，归因标签为 `existing_concentration`，原因是：performance is still dominated by existing-asset exposure。

## 汇总表

| run_code | run | sharpe | annual_return | max_drawdown | avg_extended_weight | existing_contribution | extended_contribution | top_avg_weight_asset | top_avg_weight | cap_active_rate | corr_cost | corr_qqq | attribution_label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | no-llm-action-cap | 0.2342 | 4.38% | -18.25% | 5.23% | 12.30% | 0.41% | SBUX | 33.17% | 100.00% | 0.4758 | 0.6725 | existing_concentration |
| 34 | score-only-action-cap | 0.3086 | 5.47% | -14.35% | 4.72% | 14.31% | 0.14% | GS | 33.35% | 100.00% | 0.7009 | 0.7596 | existing_concentration |
| 35 | coverage-gated-action-cap | 0.2317 | 4.67% | -25.42% | 4.56% | 15.23% | -2.06% | INTC | 31.80% | 96.99% | 0.5541 | 0.7634 | existing_concentration |
| 36 | mlp-action-cap | 0.3329 | 9.02% | -30.16% | 4.38% | 20.67% | -0.64% | COST | 33.47% | 100.00% | 0.7058 | 0.8497 | existing_concentration |
| 37 | dual-view-coverage-film | 0.1150 | 2.16% | -25.15% | 5.37% | 14.56% | -3.07% | COST | 32.89% | 97.69% | 0.8546 | 0.8253 | existing_concentration |
| 38 | dual-view-shuffle-date | 0.1206 | 2.45% | -26.10% | 4.63% | 14.03% | -2.50% | COST | 33.22% | 100.00% | 0.7869 | 0.8227 | existing_concentration |
| 39 | dual-view-shuffle-ticker | 0.4048 | 7.75% | -22.12% | 5.49% | 16.29% | 4.03% | COST | 32.86% | 98.84% | 0.8248 | 0.8297 | existing_concentration |
| 40 | dual-view-random-score | 0.4239 | 8.67% | -19.40% | 5.42% | 18.93% | 1.02% | COST | 33.10% | 100.00% | 0.7733 | 0.7947 | existing_concentration |
| BH_COST | COST-buy-and-hold | 0.4535 | 11.95% | -31.51% | 0.00% | 20.49% | 0.00% | COST | 100.00% |  | 1.0000 | 0.6546 | benchmark |
| BH_QQQ | QQQ-buy-and-hold | 0.3286 | 8.38% | -29.57% | 100.00% | 0.00% | 14.37% | QQQ | 100.00% |  | 0.6546 | 1.0000 | benchmark |

## 每个实验贡献最高的资产

| run | asset | asset_group | sum_contribution | avg_weight |
| --- | --- | --- | --- | --- |
| no-llm-action-cap | GS | existing | 6.71% | 18.97% |
| no-llm-action-cap | SBUX | existing | 6.62% | 33.17% |
| no-llm-action-cap | MRK | existing | 3.13% | 10.44% |
| score-only-action-cap | MRK | existing | 6.64% | 20.59% |
| score-only-action-cap | GS | existing | 6.55% | 33.35% |
| score-only-action-cap | COST | existing | 6.33% | 23.97% |
| coverage-gated-action-cap | MRK | existing | 8.73% | 30.23% |
| coverage-gated-action-cap | INTC | existing | 5.32% | 31.80% |
| coverage-gated-action-cap | NKE | existing | 0.65% | 21.55% |
| mlp-action-cap | AMD | existing | 13.87% | 23.76% |
| mlp-action-cap | COST | existing | 7.56% | 33.47% |
| mlp-action-cap | XLE | extended | 1.24% | 0.30% |
| dual-view-coverage-film | COST | existing | 6.61% | 32.89% |
| dual-view-coverage-film | GS | existing | 2.32% | 4.37% |
| dual-view-coverage-film | MRK | existing | 1.79% | 7.07% |
| dual-view-shuffle-date | COST | existing | 7.47% | 33.22% |
| dual-view-shuffle-date | GS | existing | 7.42% | 13.27% |
| dual-view-shuffle-date | CMCSA | existing | 1.26% | 16.93% |
| dual-view-shuffle-ticker | COST | existing | 7.33% | 32.86% |
| dual-view-shuffle-ticker | GS | existing | 7.11% | 12.00% |
| dual-view-shuffle-ticker | USO | extended | 1.83% | 1.62% |
| dual-view-random-score | GS | existing | 10.34% | 29.67% |
| dual-view-random-score | COST | existing | 7.78% | 33.10% |
| dual-view-random-score | V | existing | 1.98% | 9.54% |

## 判读规则

- 37 必须高于 33/34/35/36，且 38/39/40 不能复制 37，才可声称 dual-view evidence 有贡献。
- 如果 37 提升但仍归因为 `existing_concentration`，只能作为 action-channel 诊断，不是 candidate discovery。
- 如果任一 dual-view 负控不低于 37，不能声称模型学到了真实文本证据。

## 生成文件

- `docs\experiment_logs\phase5_6_dual_view_summary.csv`
- `docs\experiment_logs\phase5_6_dual_view_asset_contribution.csv`
- `docs\experiment_logs\phase5_6_dual_view_audit.md`
