# 覆盖感知候选事件编码器 TODO

> **给执行任务的 worker：** 实现这份清单时，优先使用 `superpowers:subagent-driven-development` 或 `superpowers:executing-plans`。按顺序执行，不要跳过验证门。

## 当前状态

- P0：研究主张、数据契约、负控框架已锁定。
- P1：`coverage-gated candidate encoder` 已实现并跑完正式实验，可作为强基座或对照，但它不是严格的 FiLM encoder。
- P1 / P2 正式实验：`p1_mlp_parameter_matched.yaml`、`p1_coverage_candidate_event_encoder.yaml`、`p1_coverage_film_candidate_event_encoder.yaml` 已跑完；当前最强的是旧 gated encoder，FiLM 2.5 结果失败。
- Reviewer 修正：真正的 `gamma * news_content_emb + beta` FiLM 已实现并通过测试；但 2.5 实验暴露出 PPO 也被 encoder 架构扰动的问题，下一步进入 2.6 DQN-only 协议修复。
- 当前 P0 结果显示 naive structured LLM state 与 shuffle 负控接近，因此不能直接声称“结构化 LLM state 已经有效”；这正是引入 Coverage-FiLM 表示层的动机。
- P2：双视图 PPO/DQN 事件表示暂缓；先完成 2.6 的 FiLM DQN-only 修复和复跑。

## 方法工作流

当前主线不是“把新闻特征直接加进 state”，而是让 **coverage pattern 条件化地调制新闻表示**。具体流程如下：

1. 先把每个 `ticker-date` 的文本证据整理成一个 `coverage pattern`，包括 `no_news_mask`、`confidence`、`ticker_relevance` 和 `days_since_last_news`。这一层的目的不是先给新闻打情绪分，而是先判断这条新闻能不能进入模型，以及该以什么强度进入。

2. 再把新闻内容本身压成一个 `news_content embedding`，例如由 `news_impact_score` 和结构化质量字段组成。这里保留的是“新闻说了什么”。

3. 然后用 **FiLM Modulation** 做核心创新：让 `coverage pattern` 经过一个小 MLP 生成 `gamma` 和 `beta`，去调制 `news_content embedding`，形成最终的 `event_emb`。这样模型学到的不是“有没有新闻”，而是“在不同覆盖状态下，新闻应该怎样影响表示”。

4. 接着把这个 `event_emb` 和价格状态一起送进 RL。PPO 继续负责组合权重，DQN 继续负责候选资产机会发现，角色分工不变，变化只发生在事件表示层。

5. 实验上先跑 `no LLM`、`score only`、`raw concat`、`parameter-matched MLP`、`FiLM`，再加 `shuffle-date`、`shuffle-ticker`、`random-score` 负控。只有当 FiLM 明显优于简单拼接和参数匹配基线，而且负控不提升，才算把创新点站住。

一句话总结：**不是把新闻特征加进 state，而是让 coverage pattern 去条件化地调制新闻表示。**

**目标：** 把当前 DeepSeek 打分后的新闻状态，升级成一个可以写进 ICAIF 论文的、可解释的 coverage-aware candidate event encoder。  
**主线：** 保持 PPO-DQN 作为决策骨架，第一阶段只引入一个最小可学习的 coverage-aware 编码器。确定性证据特征仍然保留，但只作为 encoder 输入和消融基线，不作为额外前置阶段。除非真的实现了 auxiliary objective 和 prompt aggregation，否则不要宣称自己做了完整的 PEPSY 式 reconfigurable representation。

**技术栈：** Python、pandas、NumPy、PyTorch、Stable-Baselines3、Gymnasium、pytest、YAML、FinXplore news-covered 数据集。

---

## 范围约束

- [ ] 不要把 Risk Gate 当成主贡献。
- [ ] 不要在 P0-P2 完成前加入 MoE、Mamba、完整 Transformer、MORL 或在线 LLM agent。
- [ ] 不要比较 ticker 池、日期范围、交易成本、seed、训练轮数不一致的实验。
- [ ] 不要把旧的探索性 baseline 数字直接当最终论文结果。
- [ ] 不要把 `news_impact_score = 0` 和 `no_news_mask = 1` 混为一谈。
- [ ] 不要在无新闻日伪造新闻文本。
- [ ] 不要把 gate-only encoder 宣称为 FiLM encoder。
- [ ] 不要在没有 auxiliary objective / representation alignment / prompt aggregation 时宣称完整 PEPSY-style reconfigurable representation。

---

## 阶段 0：锁定研究主张和数据契约

**目的：** 让后续所有模块都服务于同一个论文主张，而不是拆成互不相干的实验。

**主张：**

```text
Coverage-aware LLM event representations improve PPO-DQN portfolio management by explicitly modeling event impact, evidence quality, and informative missingness.
```

**涉及文件：**

- 创建或更新：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\coverage_candidate_event_encoder_log.md`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\data\processed\news_covered_18_5\llm_scores_panel_18_5.csv`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_full_structured.yaml`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\icaif_news_covered_no_llm.yaml`

- [ ] 记录固定数据集名：`news_covered_18_5`
- [ ] 记录固定 LLM 打分文件：`data/processed/news_covered_18_5/llm_scores_panel_18_5.csv`
- [ ] 记录固定股票池：18 个 existing + 5 个 extended
- [ ] 记录 P0 配置使用的训练 / 测试区间
- [ ] 记录 seed、episodes、交易成本、window size 和模型超参数
- [ ] 检查所有 P0 配置是否使用相同 ticker 池和日期范围
- [ ] 检查所有 P0 LLM state-only 配置是否满足：

```yaml
llm:
  enable_ppo_modulation: false
  dqn_q_bias_beta: 0.0
  dqn_reward_eta: 0.0
  enable_online_sentiment: false
```

- [ ] 运行配置加载检查：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_config_and_imports.py -q
```

**停止 / 继续门：**

- [ ] 只有在配置能正常加载、且 LLM 面板覆盖了实验日期后，才进入下一阶段。

---

## 阶段 1：验证当前 P0 基线证据

**目的：** 在加 encoder 之前，先判断原始结构化 LLM state 是否已经有用。

**涉及配置：**

- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\icaif_news_covered_no_llm.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_sentiment_only.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_score_only.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_score_conf_rel.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_full_structured.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_shuffle_date.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_shuffle_ticker.yaml`
- `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p0_random_score.yaml`

- [ ] 跑无 LLM baseline
- [ ] 跑 sentiment-only baseline
- [ ] 跑 `news_impact_score` only
- [ ] 跑 `news_impact_score + confidence + ticker_relevance`
- [ ] 跑完整结构化 state：`news_impact_score + confidence + ticker_relevance + no_news_mask`
- [ ] 跑 shuffle-date 负控
- [ ] 跑 shuffle-ticker 负控
- [ ] 跑 random-score 负控

**命令：**

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\icaif_news_covered_no_llm.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_sentiment_only.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_score_only.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_score_conf_rel.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_full_structured.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_shuffle_date.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_shuffle_ticker.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_random_score.yaml
```

**指标：**

- [ ] 年化收益
- [ ] Sharpe
- [ ] Sortino
- [ ] 波动率
- [ ] 最大回撤
- [ ] Calmar
- [ ] 换手率
- [ ] 交易成本敏感性
- [ ] 资产集中度

**停止 / 继续门：**

- [ ] 如果 random-score 或 shuffle 负控都能打赢完整结构化 state，就先暂停，回头查对齐和泄漏。
- [ ] 只有在负控不占优时，才继续进入最小 encoder。

---

## 阶段 2：已完成的最小 coverage-gated 候选事件编码器

**目的：** 第一阶段先引入一个小而可训练的 encoder，作为后续 FiLM encoder 的基座和对照。注意：本阶段公式是 `gate * event_embedding`，它只能叫 coverage-gated encoder，不能叫 FiLM encoder。

**概念：**

```text
evidence_quality = confidence * ticker_relevance * (1 - no_news_mask)
effective_news_impact = news_impact_score * evidence_quality
missing_pattern_id:
  0 = valid_news
  1 = low_confidence
  2 = low_relevance
  3 = no_news
```

**编码公式：**

```text
pattern_embedding = Embedding(missing_pattern_id)
event_input = [news_impact_score, confidence, ticker_relevance, evidence_quality, pattern_embedding]
event_embedding = MLP(event_input)
gate = sigmoid(MLP([evidence_quality, pattern_embedding]))
coverage_gated_event = gate * event_embedding
```

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\data.py`
- 新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\encoders.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\config.py`
- 修改或新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\build_coverage_features.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_event_features.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_event_encoder.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_candidate_event_encoder.yaml`
- 新建 smoke 配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_candidate_event_encoder_smoke.yaml`
- 新建消融配置：
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_evidence_quality.yaml`
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_effective_event_score.yaml`
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_missing_pattern.yaml`

- [x] 为 `evidence_quality` 写失败测试
- [x] 期望：

```text
confidence=0.8, ticker_relevance=0.5, no_news_mask=0 -> evidence_quality=0.4
confidence=0.8, ticker_relevance=0.5, no_news_mask=1 -> evidence_quality=0.0
```

- [x] 为 `effective_news_impact` 写失败测试
- [x] 期望：

```text
news_impact_score=-0.6, evidence_quality=0.5 -> effective_news_impact=-0.3
news_impact_score=0.0, no_news_mask=0 -> neutral-news signal
news_impact_score=0.0, no_news_mask=1 -> no-news signal, distinguished by pattern_id
```

- [x] 为 `missing_pattern_id` 写失败测试
- [x] 期望：

```text
no_news_mask=1 -> 3
no_news_mask=0, confidence<0.5 -> 1
no_news_mask=0, confidence>=0.5, ticker_relevance<0.5 -> 2
no_news_mask=0, confidence>=0.5, ticker_relevance>=0.5 -> 0
```

- [x] 实现确定性特征构建
- [x] 把新列保存到处理后的 LLM 面板，或者作为派生面板生成
- [x] 确保没有使用未来价格或未来收益来计算这些特征
- [x] 加入配置开关：

```yaml
encoder:
  type: coverage_candidate
  pattern_embedding_dim: 8
  event_hidden_dim: 32
  output_dim: 256
  ppo_aggregation: mean
  dqn_aggregation: flatten
  llm_state_cols:
    - news_impact_score
    - confidence
    - ticker_relevance
    - no_news_mask
    - evidence_quality
    - missing_pattern_id
```

- [x] 编写输出 shape 稳定性的测试
- [x] 编写 `missing_pattern_id` 改变 embedding 的测试
- [x] 编写 `no_news_mask=1` 不会退化成 neutral-news 的测试
- [x] 把 `CoverageAwareCandidateEventEncoder` 实现成 Stable-Baselines3 `BaseFeaturesExtractor`
- [x] PPO / DQN 算法本身保持不变
- [x] 把 extractor 接到 PPO 的 `policy_kwargs`
- [x] 把 extractor 接到 DQN 的 `policy_kwargs`
- [x] DQN 保留候选资产身份，使用 `dqn_aggregation: flatten`
- [x] PPO 只在组合层面使用 `ppo_aggregation: mean`
- [x] 创建三个 P1 确定性消融配置：

```yaml
# p1_evidence_quality.yaml
state_cols:
  - news_impact_score
  - confidence
  - ticker_relevance
  - no_news_mask
  - evidence_quality

# p1_effective_event_score.yaml
state_cols:
  - effective_news_impact
  - evidence_quality
  - no_news_mask

# p1_missing_pattern.yaml
state_cols:
  - effective_news_impact
  - evidence_quality
  - missing_pattern_id
  - no_news_mask
```

- [x] 运行特征测试：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_coverage_event_features.py -q
```

- [x] 运行 encoder 测试：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_coverage_event_encoder.py -q
```

- [x] 运行语法检查：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile finxplore\data.py finxplore\encoders.py finxplore\agents.py finxplore\config.py
```

- [x] 运行 encoder smoke：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_candidate_event_encoder_smoke.yaml
```

**停止 / 继续门：**

- [x] 只有在确定性特征测试、encoder 测试、语法检查和 smoke 都通过后，才进入下一阶段。
- [ ] 如果论文主张继续使用 FiLM，必须先完成阶段 2.5；不能直接把本阶段结果当 FiLM 主结果。

---

## 阶段 2.5：FiLM 化修正，也就是主创新版本

**目的：** 把 reviewer 指出的 claim / implementation mismatch 修掉。真正的 FiLM 不是 `gate * event_embedding`，而是让 coverage pattern 生成 feature-wise 的缩放和偏移：

```text
event_emb = gamma * news_content_emb + beta
```

**核心思想：**

```text
coverage_pattern =
  [no_news_mask, confidence_bin, relevance_bin, days_since_last_news_bin]

news_content_input =
  [news_impact_score, confidence, ticker_relevance, evidence_quality, effective_news_impact]

news_content_emb = MLP(news_content_input)
coverage_pattern_emb = Emb(no_news_mask)
                     + Emb(confidence_bin)
                     + Emb(relevance_bin)
                     + Emb(days_since_last_news_bin)

gamma, beta = MLP(coverage_pattern_emb)
film_event_emb = gamma * news_content_emb + beta
```

**论文表述边界：**

```text
Coverage pattern conditionally modulates event representation through FiLM.
```

不要写成：

```text
We implement PEPSY-style reconfigurable representation.
```

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\data.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\encoders.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\config.py`
- 修改或新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\build_coverage_features.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_event_features.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_film_encoder.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_film_candidate_event_encoder.yaml`
- 新建 smoke 配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_film_candidate_event_encoder_smoke.yaml`

- [x] 构造 `days_since_last_news`，只允许使用当前日及过去信息，不能看未来新闻。
- [x] 为 `days_since_last_news` 写测试：

```text
某 ticker 第一次有新闻当天 -> days_since_last_news = 0
后续连续无新闻第 1 天 -> days_since_last_news = 1
后续连续无新闻第 2 天 -> days_since_last_news = 2
不能用未来新闻把过去的 days_since_last_news 重置
```

- [x] 构造 `confidence_bin`、`relevance_bin`、`days_since_last_news_bin`。
- [x] 明确 binning 规则并写入文档，例如：

```text
confidence_bin: low / medium / high
relevance_bin: low / medium / high
days_since_last_news_bin: 0 / 1-3 / 4-10 / >10
```

- [x] 实现 `CoverageFiLMCandidateEventEncoder`。
- [x] 配置新增：

```yaml
encoder:
  type: coverage_film_candidate
  pattern_embedding_dim: 8
  event_hidden_dim: 32
  output_dim: 256
  ppo_aggregation: mean
  dqn_aggregation: flatten
  llm_state_cols:
    - news_impact_score
    - confidence
    - ticker_relevance
    - no_news_mask
    - evidence_quality
    - effective_news_impact
    - missing_pattern_id
    - confidence_bin
    - relevance_bin
    - days_since_last_news
    - days_since_last_news_bin
```

- [x] 写 FiLM 输出 shape 测试：`gamma`、`beta`、`news_content_emb` 维度必须一致。
- [x] 写测试：相同 `news_impact_score=0` 时，neutral-news 和 no-news 的 `film_event_emb` 必须不同。
- [x] 写测试：改变 `coverage_pattern` 必须改变 `gamma` 或 `beta`。
- [ ] 写诊断导出：记录 `gamma_norm`、`beta_norm`、`coverage_pattern_id`，证明 FiLM 调制确实随 coverage pattern 变化。
- [ ] 写分组诊断：比较 no-news / neutral-news、news-dense / news-sparse 下的 `gamma`、`beta` 和最终收益表现。
- [x] 写测试：`no_news_mask=1` 时，新闻内容不能被当作有效高置信新闻处理。
- [x] 写测试：DQN 仍保留 candidate identity，不能把候选资产 mean-pool 掉。
- [x] 跑 FiLM 单测：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_coverage_event_features.py tests\test_coverage_film_encoder.py -q
```

- [x] 跑语法检查：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile finxplore\data.py finxplore\encoders.py finxplore\agents.py finxplore\config.py
```

- [x] 跑 FiLM smoke：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_film_candidate_event_encoder_smoke.yaml
```

**停止 / 继续门：**

- [x] 只有 FiLM 单测、语法检查和 smoke 都通过后，才能把 FiLM 加入正式实验表。

---

## 阶段 3：P1 encoder 消融实验

**目的：** 判断真正的 FiLM encoder 是否优于原始拼接、确定性特征、参数匹配 MLP 和旧的 gated encoder。

**实验：**

- [x] `p0_full_structured.yaml`：原始结构化 baseline
- [x] `p1_evidence_quality.yaml`：加入 evidence quality
- [x] `p1_effective_event_score.yaml`：用置信度加权后的影响分数替代 raw score
- [x] `p1_missing_pattern.yaml`：加入 missing pattern
- [x] `p1_mlp_parameter_matched.yaml`：参数匹配 plain MLP baseline
- [x] `p1_coverage_candidate_event_encoder.yaml`：旧的 coverage-gated encoder baseline
- [x] `p1_coverage_film_candidate_event_encoder.yaml`：真正的 FiLM 主创新版本

**命令：**

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p0_full_structured.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_evidence_quality.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_effective_event_score.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_missing_pattern.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_mlp_parameter_matched.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_candidate_event_encoder.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_film_candidate_event_encoder.yaml
```

**预期顺序：**

```text
p1_coverage_film_candidate_event_encoder
  > p1_mlp_parameter_matched
  >= p1_coverage_candidate_event_encoder
  >= p1_missing_pattern
  >= p1_effective_event_score
  >= p1_evidence_quality
  >= p0_full_structured
```

**失败解释：**

- [x] 如果参数匹配 MLP 打赢 FiLM，不能声称 FiLM 的 coverage modulation 有贡献。
- [x] 如果旧 gated encoder 打赢 FiLM，就把 FiLM 降级为失败实验，继续使用 gated 或 deterministic adapter。
- [ ] 如果确定性特征已经打赢 learnable encoder，就把确定性特征作为主方法，encoder 放到附录。
- [ ] 如果 learnable encoder 连 raw concat 都赢不过，就不要继续做 dual-view。
- [ ] 如果只提升收益，但 MaxDD 或集中度更差，只能算诊断性结果，不能当最终结果。

**当前状态：**

- 阶段 3 已跑完：`23_主路线_覆盖感知候选事件编码器` Sharpe 最高，`25_主路线_覆盖FiLM候选事件编码器` 未能超过旧 gated encoder。
- `p1_coverage_candidate_event_encoder.yaml` 是旧 gated baseline，不是 FiLM 主实验，但目前是最强对照。
- `p1_coverage_film_candidate_event_encoder.yaml` 已实现、已测试、已跑完；2.5 结论是失败实验，下一步修协议而不是重复跑同一配置。

---

## 阶段 4：encoder 稳定性和参数控制检查

**目的：** 证明 FiLM encoder 不是因为参数更多才赢。

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\encoders.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_event_encoder.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_mlp_parameter_matched.yaml`

- [x] 增加一个参数匹配的 plain MLP extractor，不带 missing-pattern embedding
- [x] 保持输出维度与旧 coverage-gated candidate encoder 相同
- [ ] 如果新增 FiLM encoder 后参数量明显变化，更新参数匹配 MLP baseline，让输出维度和可训练参数规模尽量匹配 FiLM。
- [x] 比较 `p1_mlp_parameter_matched.yaml` 和 `p1_coverage_film_candidate_event_encoder.yaml`
- [x] 同时保留 `p1_coverage_candidate_event_encoder.yaml` 作为 gated baseline。
- [x] 跑语法检查：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile finxplore\encoders.py finxplore\agents.py
```

- [x] 跑 encoder 测试：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_coverage_event_encoder.py -q
```

- [x] 跑参数匹配 MLP baseline：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_mlp_parameter_matched.yaml
```

**停止 / 继续门：**

- [x] 已判定不进入 dual-view：FiLM 2.5 弱于旧 gated encoder，且机制上混入 PPO feature extractor 扰动；下一步先做 DQN-only 协议修复。

---

## 阶段 4.5：FiLM DQN-only 协议修复

**目的：** 修正 2.5 的实验协议污染：当 `llm.include_existing_state=false` 时，PPO 不应再被 coverage/FiLM feature extractor 改写；只有 DQN 接收候选资产事件表示。这样才能判断 FiLM 是否真的改善 candidate discovery，而不是改变 PPO 的资产配置网络。

**当前依据：**

- `25_主路线_覆盖FiLM候选事件编码器` 没有超过 `23_主路线_覆盖感知候选事件编码器`。
- 2.5 机制诊断显示收益主要来自 PPO 单一 existing 资产集中暴露，而不是 extended candidate 被有效接纳。
- 因此下一步不进入 dual-view，不继续 Risk Gate，先修复 DQN-only 协议。

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_coverage_film_encoder.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_film_dqn_only.yaml`
- 新建 smoke 配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_film_dqn_only_smoke.yaml`
- 新建公平对照配置：
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_coverage_candidate_dqn_only.yaml`
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_mlp_dqn_only.yaml`
  - `C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p1_raw_structured_dqn_only.yaml`

- [x] 在 `FinXploreAgent._encoder_policy_kwargs()` 增加保护：`policy_kind == "ppo"` 且 `include_existing_state=false` 时返回空 dict。
- [x] 同理，`policy_kind == "dqn"` 且 `include_extended_state=false` 时返回空 dict。
- [x] 写测试：`include_existing_state=false` 时 PPO 使用默认 `FlattenExtractor`，DQN 使用 `CoverageFiLMCandidateEventEncoder`。
- [x] 写测试：`include_existing_state=true` 时 PPO 仍可显式使用 FiLM extractor，保证旧功能不是被误删。
- [x] 新增 DQN-only FiLM smoke，输出目录 `results/26_快速验证_FiLM仅DQN候选事件编码器`。
- [x] 新增 DQN-only FiLM 正式实验，输出目录 `results/26_主路线_FiLM仅DQN候选事件编码器`。
- [x] 新增 DQN-only gated 对照，输出目录 `results/27_对照_覆盖Gated仅DQN候选事件编码器`。
- [x] 新增 DQN-only MLP 对照，输出目录 `results/28_对照_参数匹配MLP仅DQN候选事件编码器`。
- [x] 新增 raw structured DQN-only 对照，输出目录 `results/29_对照_原始结构化仅DQN状态`。
- [x] 26 没有弱于 27：测试 Sharpe 0.4536，高于 27 的 0.3377、28 的 0.0845 和 29 的 -0.6615；FiLM DQN-only 路线暂时保留。

**验证命令：**

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_coverage_film_encoder.py tests\test_dual_agent_interface.py -q
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile finxplore\agents.py finxplore\encoders.py finxplore\data.py finxplore\environment.py finxplore\config.py
```

**实验命令：**

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_film_dqn_only_smoke.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_film_dqn_only.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_coverage_candidate_dqn_only.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_mlp_dqn_only.yaml
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\p1_raw_structured_dqn_only.yaml
```

**停止 / 继续门：**

- [x] 26 至少超过 28，且不弱于 27；下一步允许考虑 residual FiLM 或更轻量的 dual-view，但必须先做风险/集中度诊断。
- [ ] 如果 26 超不过 27，不再投入 FiLM 结构；改做 case study 和 deterministic adapter。

---

## 阶段 2.9：收益归因审计，不新增训练

**目的：** Phase 2.8 已经说明 fixed-kappa 后 FiLM 没有跑赢参数匹配 MLP，但 32 的优势可能仍来自 PPO existing 侧的 COST 暴露，而不是真正的 DQN 候选资产发现。本阶段只做 attribution audit，不训练新模型，不修改环境语义。

**核心问题：**

```text
当前表现较好的实验，到底是 LLM / encoder 改善了候选资产发现，
还是 PPO 学成了单一 existing 资产集中持有，或只是吃到 QQQ / COST beta？
```

**涉及文件：**

- 新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\audit_phase29_attribution.py`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\09_消融_仅影响分数`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\23_主路线_覆盖感知候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\25_主路线_覆盖FiLM候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\26_主路线_FiLM仅DQN候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\30_诊断_FiLM固定Kappa候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\31_诊断_覆盖Gated固定Kappa候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\32_诊断_参数匹配MLP固定Kappa候选事件编码器`
- 读取：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\data\processed\news_covered_18_5\market_panel_18_5.csv`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\phase2_9_attribution_audit.md`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\phase2_9_attribution_summary.csv`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\phase2_9_asset_contribution.csv`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\phase2_9_key_day_attribution.csv`

**审计对象：**

- [x] `09`：score-only 强基线。
- [x] `23`：旧 coverage-gated encoder。
- [x] `25`：真正 FiLM encoder。
- [x] `26`：FiLM DQN-only 表面成功实验。
- [x] `30` / `31` / `32`：fixed-kappa 诊断实验。
- [x] COST buy-and-hold：existing 单资产暴露负控。
- [x] QQQ buy-and-hold：extended market beta 负控。

**审计指标：**

- [x] 年化收益、Sharpe、MaxDD、Calmar。
- [x] 平均 extended weight、平均 selected asset weight、accepted candidate 贡献。
- [x] existing assets / extended assets 的近似收益贡献。
- [x] 单资产贡献排行，尤其是 COST、QQQ、XLF、XLE、USO、GLD。
- [x] 与 COST / QQQ 日收益相关性。
- [x] 最大平均持仓、HHI、单资产集中度。
- [x] 大涨日 / 大跌日归因：到底是 existing 还是 extended 在贡献收益。

**解释标签：**

```text
candidate_discovery       = extended contribution 明显为正，且收益不主要来自 COST / QQQ beta
existing_concentration    = 收益主要来自 existing 单资产，尤其 COST 或 AAL / ABBV 等集中暴露
market_beta               = 与 QQQ 高相关，且 extended 或 QQQ 贡献解释大部分收益
risk_suppression          = 收益不强，但波动和 MaxDD 明显降低
negative_or_unclear       = 收益弱或归因不稳定
```

**停止 / 继续门：**

- [x] 如果 09、26、32 的收益主要来自 COST 或 existing 集中暴露，不能继续声称 encoder / LLM candidate discovery 成功。
- [x] 如果某条路线的 extended contribution 明显为正，并且超过 COST / QQQ buy-and-hold 负控，才继续做 encoder 或 action-channel 改造。
- [x] 如果所有强结果都被 existing concentration 解释，下一阶段应改为 action-channel / concentration-control 设计，而不是继续加 FiLM、MoE 或 dual-view。
- [x] 如果 09 是唯一相对干净的路线，下一阶段回到 score-only 简化主线，先做强负控和多 seed。

**执行命令：**

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile scripts\audit_phase29_attribution.py
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\audit_phase29_attribution.py
```

**当前审计结论：**

- [x] Phase 2.9 已跑完，报告见 `docs\experiment_logs\phase2_9_attribution_audit.md`。
- [x] 当前结果目录下，09 / 23 / 25 / 26 / 30 / 31 / 32 全部被归因为 `existing_concentration`，没有实验通过 `candidate_discovery` 门槛。
- [x] `23_主路线_覆盖感知候选事件编码器` 当前 Sharpe 最高，但平均持仓 95.20% 集中在 GE，收益主要来自 existing contribution，不是 extended candidate discovery。
- [x] `26_主路线_FiLM仅DQN候选事件编码器` 与 COST buy-and-hold 几乎等价，`corr_cost=0.9998`，不能作为 FiLM 机会发现成功证据。
- [x] `32_诊断_参数匹配MLP固定Kappa候选事件编码器` 虽然 fixed-kappa 后平均 extended weight 为 5.46%，但平均持仓 92.61% 仍集中在 COST，收益主要来自 existing side。
- [x] `docs\experiment_logs\encoder_case_study_2026-05-20.md` 中 09 / 23 的旧数字与当前结果目录不一致，后续结论以 Phase 2.9 审计输出为准。

---

## 阶段 5：双视图 PPO / DQN 事件表示

**目的：** 让 encoder 和 role-decoupled PPO-DQN 故事一致。

**概念：**

```text
PPO view = portfolio-level event summary
DQN view = candidate-level event evidence
```

**PPO 视图列：**

- `portfolio_event_exposure`
- `news_coverage_density`
- `average_evidence_quality`
- `event_dispersion`

**DQN 视图列：**

- `candidate_effective_news_impact`
- `candidate_evidence_quality`
- `candidate_missing_pattern_id`
- `candidate_no_news_mask`

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\environment.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\encoders.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_dual_view_event_state.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p2_dual_view_event_encoder.yaml`

- [ ] 写失败测试：PPO 观察必须拿到组合层事件摘要
- [ ] 写失败测试：DQN 观察必须拿到候选资产层事件特征
- [ ] 写失败测试：PPO 和 DQN 的事件视图不能完全相同
- [ ] 实现 PPO 事件摘要构造
- [ ] 实现 DQN 候选事件构造
- [ ] 在 `info` 里加入诊断字段：

```text
portfolio_event_exposure
news_coverage_density
average_evidence_quality
selected_effective_news_impact
selected_evidence_quality
selected_missing_pattern_id
```

- [ ] 跑测试：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests\test_dual_view_event_state.py -q
```

**停止 / 继续门：**

- [ ] 只有在双视图观察稳定、shape 固定、并且评估输出里能记录时，才继续。

---

## 阶段 6：encoder 消融和负控

**目的：** 证明 FiLM encoder 真有用，而不是只因为参数多、随机噪声、ticker 泄漏或时间错位。

**实验：**

- [ ] 原始 concat full structured state
- [ ] 确定性 evidence features
- [ ] 仅 learnable pattern embedding
- [ ] 参数匹配 MLP
- [ ] 旧 coverage-gated candidate encoder
- [ ] coverage-FiLM candidate encoder
- [ ] dual-view coverage-FiLM candidate encoder
- [ ] dual-view + shuffled dates
- [ ] dual-view + shuffled tickers
- [ ] dual-view + random scores

**必须满足：**

```text
raw concat
  < deterministic evidence features
  < parameter-matched MLP / old gated encoder
  < coverage-FiLM candidate encoder
  <= dual-view coverage-FiLM encoder

negative controls should not match true FiLM or dual-view FiLM encoder
```

**指标：**

- [ ] 年化收益
- [ ] Sharpe
- [ ] Sortino
- [ ] 最大回撤
- [ ] Calmar
- [ ] 波动率
- [ ] 换手率
- [ ] 资产集中度
- [ ] extended assets 接纳率
- [ ] USO / XOM / GLD 集中度检查

**停止 / 继续门：**

- [ ] 如果 FiLM 或 dual-view FiLM 提升 Sharpe，但 MaxDD 或集中度更差，不能算最终成功。
- [ ] 如果 FiLM 打赢 raw concat、参数匹配 MLP 和旧 gated encoder，且负控不提升，就可以作为主方法。
- [ ] 如果 FiLM 连 deterministic features 都打不过，那就退回更简单的 deterministic adapter。
- [ ] 如果 shuffle-date 或 shuffle-ticker 接近真实 FiLM，不能声称模型学到了真实文本证据。

---

## 阶段 7：决策轨迹和 evidence 审计

**目的：** 给论文准备可解释案例。

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\environment.py`
- 新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\export_decision_traces.py`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\results\<run_name>\decision_trace.csv`

**轨迹字段：**

```text
date
selected_extended_ticker
dqn_action
accepted
delta_sr
reward_ppo
reward_dqn
news_impact_score
confidence
ticker_relevance
no_news_mask
evidence_quality
effective_news_impact
missing_pattern_id
coverage_pattern_id
selected_days_since_last_news
film_gamma_norm
film_beta_norm
portfolio_event_exposure
news_coverage_density
portfolio_value
daily_return
turnover
```

- [ ] 给 environment 的 `info` 加上 trace 字段
- [ ] 每一步都保留 `dual_rewards`
- [ ] 在 train / evaluate 时保存轨迹字段
- [ ] 导出成功接纳的正例
- [ ] 导出被拒绝的低证据案例
- [ ] 导出“证据高但仍亏钱”的失败案例
- [ ] 导出 no-news fallback 案例

**案例目标：**

- [ ] 3 个成功接纳的正向案例
- [ ] 3 个低置信 / 无新闻拒绝案例
- [ ] 2 个高证据但仍亏钱的案例
- [ ] 2 个 no-news fallback 案例

---

## 阶段 8：子群体和鲁棒性分析

**目的：** 看 encoder 在什么情况下有效，什么情况下失效。

**涉及文件：**

- 修改或新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\analyze_results.py`
- 修改或新建：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\scripts\make_icaif_figures.py`
- 输出：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\coverage_encoder_analysis.md`

- [ ] 按新闻密度划分测试日：高 vs 低
- [ ] 按波动率划分测试日：高 vs 低
- [ ] 按 evidence quality 划分测试日：高 vs 低
- [ ] 对比 no-news days 和 neutral-news days
- [ ] 报告交易成本敏感性
- [ ] 报告集中度敏感性
- [ ] 报告资产级贡献和失败案例

**图表清单：**

- [ ] 净值曲线
- [ ] 回撤曲线
- [ ] 滚动 Sharpe 曲线
- [ ] 换手率曲线
- [ ] 资产集中度条形图
- [ ] encoder 消融表
- [ ] 负控表
- [ ] 案例轨迹表

---

## 阶段 9：可选的保守 DQN Scout

**目的：** 只有在 encoder 提升收益但带来集中度或回撤问题时，才考虑修 DQN 的过度乐观。

**不要在 Phase 6 之前启动这一阶段。**

**概念：**

```text
selection_score = Q(asset) - lambda_uncertainty * uncertainty(asset)
uncertainty(asset) = no_news_mask + (1 - confidence) + (1 - ticker_relevance)
```

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\agents.py`
- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\environment.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_conservative_dqn_scout.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p3_conservative_dqn_scout.yaml`

- [ ] 写测试：低证据资产应有更低的选择分数
- [ ] 写测试：no-news 资产不会因为 Q 值高就被自动拒绝
- [ ] 加入配置：

```yaml
llm:
  dqn_uncertainty_penalty_lambda: 0.01
```

- [ ] 实现保守选择分数
- [ ] 记录 raw Q、uncertainty penalty 和最终选择分数
- [ ] 与 vanilla DQN 在相同 encoder state 上比较

**停止 / 继续门：**

- [ ] 只有在 MaxDD / 集中度改善，且 Sharpe 没被毁掉时，才保留这一阶段。

---

## 阶段 10：可选硬约束 Gate v2

**目的：** 只有在保守 DQN 仍然无法解决集中度问题时，再考虑硬约束门控。

**不要把旧的多 lambda 线性 Risk Gate 当成主结果。**

**推荐规则：**

```text
accept if:
delta_sr > 0
and evidence_quality > alpha
and marginal_volatility < limit
and selected_asset_weight < cap
and selected_asset_recent_accept_count < concentration_limit
```

**涉及文件：**

- 修改：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\finxplore\environment.py`
- 测试：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\tests\test_hard_constraint_gate.py`
- 新建配置：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\configs\p3_hard_constraint_gate_v2.yaml`

- [ ] 写测试：`delta_sr <= 0` 时必须拒绝候选资产
- [ ] 写测试：启用证据阈值后，低 evidence quality 必须拒绝
- [ ] 写测试：资产集中度 cap 必须拒绝重复过度选择
- [ ] 写测试：高质量证据在风险限制满足时可以通过
- [ ] 每个门控条件都要单独记录

**停止 / 继续门：**

- [ ] 只把它作为次级贡献，前提是确实改善了风险指标，且不是手工过拟合。

---

## 阶段 11：论文级文档

**目的：** 让方法能经得起 ICAIF 审稿。

**涉及文件：**

- 创建或更新：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\ICAIF_ARTIFACT_NOTES.md`
- 创建或更新：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\method_coverage_candidate_event_encoder.md`
- 创建或更新：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\experiment_logs\coverage_candidate_event_encoder_log.md`
- 创建或更新：`C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction\docs\figure_briefs\coverage_film_event_encoding_figure_brief.md`

- [ ] 把 `no_news_mask` 定义成 informative missingness
- [ ] 把 neutral news 和 no-news 分开定义
- [ ] 定义 `evidence_quality`
- [ ] 定义 `effective_news_impact`
- [ ] 定义 `missing_pattern_id`
- [ ] 定义 `days_since_last_news`，并说明它只使用历史新闻覆盖情况。
- [ ] 定义 `coverage pattern`：`no_news_mask + confidence_bin + relevance_bin + days_since_last_news_bin`。
- [ ] 定义 FiLM 调制公式：`event_emb = gamma * news_content_emb + beta`。
- [ ] 解释为什么不对缺失新闻做插值
- [ ] 解释为什么 PPO 和 DQN 要拿到不同的 event view
- [ ] 解释为什么 PPO-DQN 只是决策骨架，不是主要创新
- [ ] 明确旧 `coverage-gated encoder` 是 baseline / diagnostic，不是 FiLM 主方法。
- [ ] 增加跨领域 Related Work / Motivation：公共卫生预警、灾害响应、供应链风险、事件预测 agent、新闻推荐 RL 都把新闻文本作为事件观测或风险证据；本文差异是 `news-as-evidence representation`，不是 online LLM trading agent。
- [ ] 记录方法架构图 brief：`docs\figure_briefs\coverage_film_event_encoding_figure_brief.md`。
- [ ] 记录已生成的探索性架构图图片：`C:\Users\26318\.codex\generated_images\019e26df-d3d4-7593-bd2d-088f10bcf3a6\ig_075053577079b511016a0c6a0bdca881958eb90627787ee826.png`。
- [ ] 后续正式投稿前，将探索性图片重绘为可编辑 SVG / PPT，并核对最终实现是否仍然符合图中模块。
- [ ] 记录最终实验使用的所有配置
- [ ] 记录最终实验使用的所有数据文件
- [ ] 记录所有随机种子
- [ ] 记录所有指标和画图命令

**建议方法段落：**

```text
We introduce a coverage-FiLM candidate event encoder that transforms incomplete LLM-scored news into role-specific representations for portfolio allocation and opportunity scouting. Instead of imputing missing news, the encoder treats no-news observations as informative missingness and uses coverage patterns derived from confidence, ticker relevance, no-news masks, and historical news gaps to conditionally modulate event representations before they enter PPO-DQN decision states.
```

---

## 阶段 12：最终结果前的验证

**目的：** 防止论文结论依赖坏代码、错数据或旧结果。

- [ ] 跑语法检查：

```powershell
cd C:\Users\26318\Desktop\FinRL-Tutorials-master\FinXplore_Reproduction
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m py_compile finxplore\data.py finxplore\environment.py finxplore\agents.py finxplore\encoders.py finxplore\evaluation.py
```

- [ ] 跑单元测试：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe -m pytest tests -q
```

- [ ] 跑 news-covered smoke：

```powershell
C:\Users\26318\anaconda3\envs\torch2.5.1\python.exe scripts\run_experiment.py --config configs\icaif_news_covered_smoke.yaml
```

- [ ] 重新从最终 CSV 生成报告
- [ ] 重新从最终 CSV 生成图
- [ ] 检查最终报告是否使用 compounded net value 和标准 max drawdown
- [ ] 检查所有最终比较是否使用相同日期范围和 ticker 池
- [ ] 检查负控是否进入最终表格
- [ ] 检查没有把旧的探索性结果误写进最终论文表格

---

## 最终论文结论选择

- [ ] 如果 coverage-FiLM encoder 打赢 raw concat、参数匹配 MLP、旧 gated encoder，且负控不提升：

```text
Claim: Coverage-FiLM candidate event encoding improves LLM-assisted PPO-DQN portfolio management by conditionally modulating textual event representations with evidence quality and informative missingness.
```

- [ ] 如果确定性特征打赢 FiLM encoder：

```text
Claim: A lightweight coverage-aware event adapter is sufficient; learnable reconfiguration is unnecessary under this data scale.
```

- [ ] 如果提升只出现在新闻密集期或高波动期：

```text
Claim: Coverage-aware LLM event states provide regime-dependent benefits rather than universal improvement.
```

- [ ] 如果负控也一起提升：

```text
Do not claim LLM evidence contribution. Audit leakage, data alignment, and feature-count effects first.
```
