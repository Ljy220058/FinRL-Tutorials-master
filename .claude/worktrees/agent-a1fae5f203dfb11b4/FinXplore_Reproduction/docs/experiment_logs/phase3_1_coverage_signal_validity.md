# Phase 3.1 Coverage Signal Validity Audit

## 目的

本审计只做离线统计：把 LLM coverage pattern 视为决策日可见证据，检查其与未来收益和波动目标的关系，不训练模型。

## 结论

- has-news ticker-days: `26826`，no-news ticker-days: `5581`。
- no-news 平均 `coverage_quality` 为 `0.000%`，has-news 平均为 `39.512%`。
- high-confidence/high-relevance 新闻的 5 日平均收益为 `0.248%`，low-quality 新闻为 `0.204%`。
- 如果相关性绝对值很小，这说明 coverage pattern 更适合作为 reliability gate，而不是直接当作强收益预测器。

## 分组均值

| group | n | no_news_share | mean_news_impact_score | mean_effective_score | mean_coverage_quality | mean_days_since_last_news | mean_next_day_return | mean_return_5d | mean_next_day_volatility | mean_volatility_5d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_ticker_days | 32407 | 17.222% | 1.320% | 0.976% | 32.707% | 0.3034 | 0.043% | 0.208% | 1.439% | 1.741% |
| has_news | 26826 | 0.000% | 1.594% | 1.179% | 39.512% | 0.0000 | 0.056% | 0.223% | 1.486% | 1.793% |
| no_news | 5581 | 100.000% | 0.000% | 0.000% | 0.000% | 1.7615 | -0.015% | 0.134% | 1.212% | 1.493% |
| neutral_news_score0_has_news | 13595 | 0.000% | 0.000% | 0.000% | 18.076% | 0.0000 | 0.039% | 0.210% | 1.416% | 1.729% |
| score0_no_news | 5581 | 100.000% | 0.000% | 0.000% | 0.000% | 1.7615 | -0.015% | 0.134% | 1.212% | 1.493% |
| high_conf_high_rel_news | 11692 | 0.000% | 3.597% | 2.678% | 68.263% | 0.0000 | 0.073% | 0.248% | 1.565% | 1.858% |
| low_conf_or_low_rel_news | 15134 | 0.000% | 0.047% | 0.021% | 17.299% | 0.0000 | 0.042% | 0.204% | 1.425% | 1.743% |
| extended_assets | 7045 | 26.998% | 0.487% | 0.417% | 27.995% | 0.6248 | 0.035% | 0.174% | 1.238% | 1.476% |

## 最大相关性绝对值 Top 16

| group | signal | target | n | value |
| --- | --- | --- | --- | --- |
| all_ticker_days | coverage_quality | volatility_5d | 32384 | 0.0806 |
| all_ticker_days | days_since_last_news | volatility_5d | 32384 | -0.0743 |
| all_ticker_days | coverage_quality | next_day_volatility | 32384 | 0.0718 |
| has_news | news_impact_score | volatility_5d | 26804 | -0.0591 |
| has_news | effective_score | volatility_5d | 26804 | -0.0571 |
| all_ticker_days | days_since_last_news | next_day_volatility | 32384 | -0.0564 |
| extended_assets | days_since_last_news | volatility_5d | 7040 | -0.0554 |
| all_ticker_days | news_impact_score | volatility_5d | 32384 | -0.0527 |
| extended_assets | days_since_last_news | next_day_volatility | 7040 | -0.0526 |
| all_ticker_days | effective_score | volatility_5d | 32384 | -0.0511 |
| has_news | coverage_quality | next_day_volatility | 26804 | 0.0510 |
| has_news | coverage_quality | volatility_5d | 26804 | 0.0501 |
| extended_assets | coverage_quality | volatility_5d | 7040 | 0.0463 |
| extended_assets | coverage_quality | next_day_volatility | 7040 | 0.0376 |
| extended_assets | coverage_quality | return_5d | 7040 | 0.0325 |
| has_news | news_impact_score | next_day_volatility | 26804 | -0.0314 |

## 输出

- `docs\experiment_logs\phase3_1_coverage_signal_validity.csv`
- `docs\experiment_logs\phase3_1_coverage_signal_validity.md`
