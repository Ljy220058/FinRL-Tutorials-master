# FinXplore Config Phase Map

This directory keeps runnable experiment configs. Use this map before launching a long run.

## Current Encoder Mainline

Run these for the current coverage-aware encoder evidence chain.

| Phase | Config | Output |
|---|---|---|
| P0 baseline | `icaif_news_covered_no_llm.yaml` | `results/01_基线_无LLM` |
| P0 signal baseline | `p0_sentiment_only.yaml` | `results/02_消融_仅情绪等级` |
| P0 signal baseline | `p0_score_only.yaml` | `results/09_消融_仅影响分数` |
| P0 signal baseline | `p0_score_conf_rel.yaml` | `results/10_消融_分数加置信度相关性` |
| P0 structured state | `p0_full_structured.yaml` | `results/11_消融_完整结构化事件状态` |
| P0 negative control | `p0_shuffle_date.yaml` | `results/12_负控_按股票打乱日期` |
| P0 negative control | `p0_shuffle_ticker.yaml` | `results/13_负控_按日期打乱股票` |
| P0 negative control | `p0_random_score.yaml` | `results/14_负控_随机影响分数` |
| P1 deterministic feature | `p1_evidence_quality.yaml` | `results/20_消融_证据质量特征` |
| P1 deterministic feature | `p1_effective_event_score.yaml` | `results/21_消融_有效事件分数` |
| P1 deterministic feature | `p1_missing_pattern.yaml` | `results/22_消融_缺失模式特征` |
| P2 encoder mainline | `p1_coverage_candidate_event_encoder.yaml` | `results/23_主路线_覆盖感知候选事件编码器` |
| P2 parameter control | `p1_mlp_parameter_matched.yaml` | `results/24_对照_参数匹配MLP事件编码器` |

## Compatibility Configs

| Config | Status |
|---|---|
| `p1_coverage_reconfigurable_encoder.yaml` | Legacy name; internally uses `encoder.type: coverage_candidate`. Prefer `p1_coverage_candidate_event_encoder.yaml`. |
| `p1_coverage_reconfigurable_encoder_smoke.yaml` | Legacy smoke name. Prefer `p1_coverage_candidate_event_encoder_smoke.yaml`. |

## Diagnostic / Not Current Mainline

Risk Gate configs are retained only for reproducibility of earlier diagnostics. They should not be used for the current encoder evidence chain.

| Config | Output | Status |
|---|---|---|
| `risk_gate_full.yaml` | `results/07_风险门控_完整风险惩罚` | Diagnostic only |
| `evidence_conditioned_risk_gate.yaml` | `results/08_风险门控_证据条件风险惩罚` | Diagnostic only |
| `risk_gate_volatility_only.yaml` | historical optional run | Diagnostic only |
| `risk_gate_volatility_turnover.yaml` | historical optional run | Diagnostic only |

## Old Paper Reproduction

Configs with `icaif_paper_*` and `icaif_*smoke*` belong to old paper-reproduction or smoke-test paths. They are not the current `news_covered_18_5` encoder mainline unless explicitly selected.
