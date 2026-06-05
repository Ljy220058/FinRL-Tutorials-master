# Phase 3.1 No-news / MNAR Diagnostic Audit

## 目的

本审计检查 `no_news_mask=1` 是否真表示 `date + tic` 无可用新闻，并比较 no-news、neutral-news 和 news-dense / news-sparse 条件下的 capped action-channel 表现。

## 结论

no_news_mask 的数据语义检查通过；但当前 Phase 3 capped 结果仍不能证明模型稳定利用了 informative missingness。

- 语义违规总数：`0`。
- no-news ticker-days：`5581`，平均 evidence quality `0.00%`。
- neutral-news ticker-days：`13595`，平均 confidence `28.93%`，平均 relevance `58.55%`。
- 解释边界：no-news 与 neutral-news 在输入上可区分，但 Phase 3.0-B 的负控已失败，所以不能把收益提升归因给真实 LLM evidence。

## 数据语义检查

| check | violations |
| --- | --- |
| no_news_mask_1_requires_has_news_0 | 0 |
| no_news_mask_1_requires_news_count_0 | 0 |
| has_news_1_requires_no_news_mask_0 | 0 |
| neutral_news_is_not_no_news | 0 |

## Panel 输入差异

| group | rows | date_count | ticker_count | no_news_share | has_news_share | avg_news_count | avg_news_impact_score | avg_confidence | avg_ticker_relevance | avg_evidence_quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_ticker_days | 32407 | 1409 | 23 | 17.22% | 82.78% | 2.7904 | 0.0132 | 0.4045 | 0.6004 | 32.71% |
| no_news_ticker_days | 5581 | 1305 | 23 | 100.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% |
| has_news_ticker_days | 26826 | 1403 | 23 | 0.00% | 100.00% | 3.3710 | 0.0159 | 0.4886 | 0.7253 | 39.51% |
| neutral_news_ticker_days | 13595 | 1403 | 23 | 0.00% | 100.00% | 3.0121 | 0.0000 | 0.2893 | 0.5855 | 18.08% |

## 各实验选中候选资产的 coverage 构成

| run_code | run | selected_no_news_share | selected_neutral_news_share | selected_valid_nonzero_news_share | selected_low_quality_news_share | avg_selected_confidence | avg_selected_ticker_relevance | avg_selected_evidence_quality | join_missing_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | no-llm-action-cap | 10.42% | 48.61% | 36.11% | 4.86% | 42.03% | 62.38% | 32.05% | 0 |
| 34 | score-only-action-cap | 9.03% | 47.92% | 40.74% | 2.31% | 43.54% | 68.02% | 35.12% | 0 |
| 34a | score-cap-shuffle-date | 2.31% | 59.03% | 30.32% | 8.33% | 41.06% | 61.17% | 28.64% | 0 |
| 34b | score-cap-shuffle-ticker | 3.24% | 57.64% | 32.87% | 6.25% | 42.06% | 63.26% | 30.48% | 0 |
| 34c | score-cap-random-score | 10.42% | 40.05% | 45.60% | 3.94% | 45.53% | 67.82% | 37.40% | 0 |
| 35 | coverage-gated-action-cap | 20.37% | 34.03% | 43.98% | 1.62% | 42.47% | 64.95% | 36.86% | 0 |
| 36 | mlp-action-cap | 16.20% | 42.82% | 37.50% | 3.47% | 40.51% | 61.33% | 32.40% | 0 |

## Selected Event Group 指标

| run_code | run | group | n_steps | annual_return | annual_volatility | sharpe | max_drawdown | turnover | accept_rate | selected_no_news_rate | avg_evidence_quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | no-llm-action-cap | selected_neutral_news | 210 | -9.33% | 19.10% | -0.4887 | -21.58% | 12.19% | 53.81% | 0.00% | 18.94% |
| 33 | no-llm-action-cap | selected_no_news | 45 | -21.42% | 17.36% | -1.2336 | -9.14% | 12.88% | 40.00% | 100.00% | 0.00% |
| 33 | no-llm-action-cap | selected_valid_nonzero_news | 156 | 24.38% | 17.83% | 1.3676 | -6.08% | 11.37% | 52.56% | 0.00% | 60.76% |
| 34 | score-only-action-cap | selected_neutral_news | 207 | 7.96% | 17.28% | 0.4608 | -10.13% | 11.59% | 45.89% | 0.00% | 18.63% |
| 34 | score-only-action-cap | selected_no_news | 39 | 25.56% | 19.20% | 1.3308 | -4.64% | 10.93% | 48.72% | 100.00% | 0.00% |
| 34 | score-only-action-cap | selected_valid_nonzero_news | 176 | -8.90% | 18.01% | -0.4939 | -16.56% | 11.86% | 48.86% | 0.00% | 63.39% |
| 34a | score-cap-shuffle-date | selected_neutral_news | 255 | -0.39% | 17.83% | -0.0220 | -18.08% | 9.11% | 49.41% | 0.00% | 15.81% |
| 34a | score-cap-shuffle-date | selected_no_news | 10 | 75.49% | 5.53% | 13.6457 | -0.14% | 10.18% | 40.00% | 100.00% | 0.00% |
| 34a | score-cap-shuffle-date | selected_valid_nonzero_news | 131 | 16.83% | 18.23% | 0.9230 | -6.77% | 9.44% | 51.91% | 0.00% | 58.31% |
| 34b | score-cap-shuffle-ticker | selected_neutral_news | 249 | -9.51% | 17.65% | -0.5390 | -20.39% | 9.72% | 54.22% | 0.00% | 16.58% |
| 34b | score-cap-shuffle-ticker | selected_no_news | 14 | 97.44% | 15.94% | 6.1117 | -2.18% | 10.91% | 71.43% | 100.00% | 0.00% |
| 34b | score-cap-shuffle-ticker | selected_valid_nonzero_news | 142 | 19.35% | 17.62% | 1.0983 | -11.05% | 11.20% | 54.93% | 0.00% | 59.80% |
| 34c | score-cap-random-score | selected_neutral_news | 173 | 20.63% | 18.25% | 1.1307 | -8.65% | 11.39% | 46.24% | 0.00% | 19.07% |
| 34c | score-cap-random-score | selected_no_news | 45 | -26.57% | 12.94% | -2.0542 | -6.19% | 11.28% | 42.22% | 100.00% | 0.00% |
| 34c | score-cap-random-score | selected_valid_nonzero_news | 197 | -14.88% | 18.16% | -0.8190 | -19.38% | 12.16% | 37.56% | 0.00% | 63.51% |
| 35 | coverage-gated-action-cap | selected_neutral_news | 147 | -2.73% | 20.13% | -0.1357 | -15.03% | 11.87% | 43.54% | 0.00% | 22.82% |
| 35 | coverage-gated-action-cap | selected_no_news | 88 | 15.41% | 19.91% | 0.7739 | -15.25% | 10.95% | 44.32% | 100.00% | 0.00% |
| 35 | coverage-gated-action-cap | selected_valid_nonzero_news | 190 | -1.13% | 20.19% | -0.0558 | -15.61% | 12.08% | 48.42% | 0.00% | 65.49% |
| 36 | mlp-action-cap | selected_neutral_news | 185 | 47.73% | 25.96% | 1.8385 | -10.05% | 10.32% | 41.62% | 0.00% | 17.38% |
| 36 | mlp-action-cap | selected_no_news | 70 | 37.99% | 24.64% | 1.5415 | -12.42% | 9.95% | 51.43% | 100.00% | 0.00% |
| 36 | mlp-action-cap | selected_valid_nonzero_news | 162 | -45.81% | 29.89% | -1.5326 | -38.59% | 10.62% | 42.59% | 0.00% | 64.87% |

## News Density Day Group 指标

| run_code | run | group | n_steps | annual_return | annual_volatility | sharpe | max_drawdown | turnover | accept_rate | selected_no_news_rate | avg_evidence_quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 33 | no-llm-action-cap | news_dense_day | 228 | 13.25% | 19.21% | 0.6896 | -12.58% | 12.19% | 52.19% | 0.00% | 35.00% |
| 33 | no-llm-action-cap | news_sparse_day | 46 | 31.79% | 17.79% | 1.7866 | -6.83% | 10.99% | 60.87% | 30.43% | 25.50% |
| 34 | score-only-action-cap | news_dense_day | 228 | 10.81% | 17.70% | 0.6109 | -12.03% | 12.01% | 47.37% | 0.00% | 39.34% |
| 34 | score-only-action-cap | news_sparse_day | 46 | 30.77% | 18.80% | 1.6365 | -8.28% | 12.14% | 36.96% | 41.30% | 22.65% |
| 34a | score-cap-shuffle-date | news_dense_day | 228 | 12.72% | 17.96% | 0.7082 | -13.38% | 9.58% | 47.81% | 0.00% | 29.12% |
| 34a | score-cap-shuffle-date | news_sparse_day | 46 | 32.42% | 18.94% | 1.7113 | -8.43% | 8.72% | 52.17% | 10.87% | 26.85% |
| 34b | score-cap-shuffle-ticker | news_dense_day | 228 | 11.55% | 17.81% | 0.6488 | -12.64% | 10.72% | 52.19% | 0.00% | 31.65% |
| 34b | score-cap-shuffle-ticker | news_sparse_day | 46 | 30.72% | 18.97% | 1.6193 | -8.52% | 9.63% | 58.70% | 15.22% | 26.05% |
| 34c | score-cap-random-score | news_dense_day | 228 | 11.65% | 17.91% | 0.6508 | -13.44% | 12.06% | 37.72% | 0.00% | 43.56% |
| 34c | score-cap-random-score | news_sparse_day | 46 | 29.72% | 18.58% | 1.5995 | -8.09% | 12.61% | 41.30% | 32.61% | 24.41% |
| 35 | coverage-gated-action-cap | news_dense_day | 228 | 15.50% | 20.08% | 0.7717 | -10.12% | 11.99% | 46.05% | 0.00% | 46.12% |
| 35 | coverage-gated-action-cap | news_sparse_day | 46 | -3.51% | 19.92% | -0.1762 | -9.95% | 11.23% | 30.43% | 67.39% | 13.17% |
| 36 | mlp-action-cap | news_dense_day | 228 | 7.65% | 27.57% | 0.2776 | -19.22% | 10.50% | 44.74% | 0.00% | 37.88% |
| 36 | mlp-action-cap | news_sparse_day | 46 | -34.99% | 25.76% | -1.3582 | -14.00% | 9.72% | 43.48% | 52.17% | 12.61% |

## 生成文件

- `docs\experiment_logs\phase3_1_no_news_panel_semantics.csv`
- `docs\experiment_logs\phase3_1_no_news_selected_summary.csv`
- `docs\experiment_logs\phase3_1_no_news_group_metrics.csv`
- `docs\experiment_logs\phase3_1_no_news_mnar_audit.md`
