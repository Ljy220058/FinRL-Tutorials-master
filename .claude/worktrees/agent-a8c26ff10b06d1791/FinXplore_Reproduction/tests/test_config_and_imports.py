from pathlib import Path

from finxplore.config import PROJECT_ROOT, load_config, validate_config


def test_paper_config_loads_and_validates():
    config = load_config("configs/icaif_paper_no_llm.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)
    assert config["system"]["output_dir"] == "results/90_旧论文复现_基线_无LLM"


def test_smoke_config_loads_and_validates():
    config = load_config("configs/icaif_smoke.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)
    assert config["agent1"]["total_episodes"] == 1


def test_config_paths_are_present():
    assert Path(PROJECT_ROOT / "configs" / "icaif_paper_no_llm.yaml").exists()
    assert Path(PROJECT_ROOT / "configs" / "icaif_llm_extension.yaml").exists()


def test_parameter_matched_mlp_config_loads_and_validates():
    config = load_config("configs/p1_mlp_parameter_matched.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)
    assert config["encoder"]["type"] == "parameter_matched_mlp"
    assert config["system"]["output_dir"] == "results/24_对照_参数匹配MLP事件编码器"


def test_coverage_film_config_loads_and_validates():
    config = load_config("configs/p1_coverage_film_candidate_event_encoder.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)
    assert config["encoder"]["type"] == "coverage_film_candidate"
    assert config["system"]["output_dir"] == "results/25_主路线_覆盖FiLM候选事件编码器"


def test_coverage_film_dqn_only_config_loads_and_validates():
    config = load_config("configs/p1_coverage_film_dqn_only.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)
    assert config["encoder"]["type"] == "coverage_film_candidate"
    assert config["llm"]["include_existing_state"] is False
    assert config["llm"]["include_extended_state"] is True
    assert config["system"]["output_dir"] == "results/26_主路线_FiLM仅DQN候选事件编码器"


def test_phase26_dqn_only_control_configs_load_and_validate():
    expected = {
        "configs/p1_coverage_candidate_dqn_only.yaml": "results/27_对照_覆盖Gated仅DQN候选事件编码器",
        "configs/p1_mlp_dqn_only.yaml": "results/28_对照_参数匹配MLP仅DQN候选事件编码器",
        "configs/p1_raw_structured_dqn_only.yaml": "results/29_对照_原始结构化仅DQN状态",
    }
    for config_path, output_dir in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["llm"]["include_existing_state"] is False
        assert config["llm"]["include_extended_state"] is True
        assert config["system"]["output_dir"] == output_dir


def test_phase28_fixed_kappa_diagnostic_configs_load_and_validate():
    expected = {
        "configs/p1_coverage_film_fixed_kappa.yaml": (
            "coverage_film_candidate",
            "results/30_诊断_FiLM固定Kappa候选事件编码器",
        ),
        "configs/p1_coverage_candidate_fixed_kappa.yaml": (
            "coverage_candidate",
            "results/31_诊断_覆盖Gated固定Kappa候选事件编码器",
        ),
        "configs/p1_mlp_fixed_kappa.yaml": (
            "parameter_matched_mlp",
            "results/32_诊断_参数匹配MLP固定Kappa候选事件编码器",
        ),
    }
    for config_path, (encoder_type, output_dir) in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["encoder"]["type"] == encoder_type
        assert config["env"]["ppo_action_includes_kappa"] is False
        assert config["interaction"]["kappa"] == 0.1
        assert config["llm"]["include_existing_state"] is False
        assert config["llm"]["include_extended_state"] is True
        assert config["system"]["device"] == "cpu"
        assert config["system"]["output_dir"] == output_dir


def test_phase30_action_channel_cap_configs_load_and_validate():
    expected = {
        "configs/p3_no_llm_action_cap.yaml": "results/33_诊断_动作通道_无LLM_集中度上限",
        "configs/p3_score_only_action_cap.yaml": "results/34_诊断_动作通道_仅影响分数_集中度上限",
        "configs/p3_coverage_gated_action_cap.yaml": "results/35_诊断_动作通道_覆盖Gated_集中度上限",
        "configs/p3_mlp_action_cap.yaml": "results/36_诊断_动作通道_参数匹配MLP_集中度上限",
        "configs/p3_34a_score_cap_shuffle_date.yaml": "results/34a_score_cap_shuffle_date",
        "configs/p3_34b_score_cap_shuffle_ticker.yaml": "results/34b_score_cap_shuffle_ticker",
        "configs/p3_34c_score_cap_random_score.yaml": "results/34c_score_cap_random_score",
    }
    for config_path, output_dir in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["system"]["device"] == "cpu"
        assert config["interaction"]["kappa"] == 0.1
        assert config["env"]["max_existing_weight"] == 0.35
        assert config["env"]["ppo_action_includes_kappa"] is False
        assert config["system"]["output_dir"] == output_dir


def test_phase5_dual_view_event_encoder_config_loads_and_validates():
    config = load_config("configs/p2_dual_view_event_encoder.yaml", base_dir=PROJECT_ROOT)
    validate_config(config)

    assert config["llm"]["event_view_mode"] == "dual_view"
    assert config["llm"]["include_existing_state"] is True
    assert config["llm"]["include_extended_state"] is True
    assert config["env"]["max_existing_weight"] == 0.35
    assert config["env"]["ppo_action_includes_kappa"] is False
    assert config["interaction"]["kappa"] == 0.1
    assert config["encoder"]["type"] == "coverage_film_candidate"
    assert config["encoder"]["llm_state_cols"] == [
        "candidate_effective_news_impact",
        "candidate_evidence_quality",
        "candidate_missing_pattern_id",
        "candidate_no_news_mask",
    ]
    assert config["system"]["device"] == "cpu"
    assert config["system"]["output_dir"] == "results/37_主路线_双视图覆盖FiLM候选事件编码器"


def test_phase6_dual_view_negative_control_configs_load_and_validate():
    expected = {
        "configs/p2_dual_view_shuffle_date.yaml": "results/38_负控_双视图_打乱日期",
        "configs/p2_dual_view_shuffle_ticker.yaml": "results/39_负控_双视图_打乱股票",
        "configs/p2_dual_view_random_score.yaml": "results/40_负控_双视图_随机影响分数",
    }
    for config_path, output_dir in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["llm"]["event_view_mode"] == "dual_view"
        assert config["llm"]["include_existing_state"] is True
        assert config["llm"]["include_extended_state"] is True
        assert config["env"]["max_existing_weight"] == 0.35
        assert config["env"]["ppo_action_includes_kappa"] is False
        assert config["encoder"]["type"] == "coverage_film_candidate"
        assert config["encoder"]["llm_state_cols"] == [
            "candidate_effective_news_impact",
            "candidate_evidence_quality",
            "candidate_missing_pattern_id",
            "candidate_no_news_mask",
        ]
        assert config["system"]["device"] == "cpu"
        assert config["system"]["output_dir"] == output_dir


def test_phase32_reliability_gated_action_cap_configs_load_and_validate():
    expected = {
        "configs/41_raw_concat_action_cap.yaml": {
            "output_dir": "results/41_\u8bca\u65ad_RawConcat\u4e8b\u4ef6\u72b6\u6001_\u96c6\u4e2d\u5ea6\u4e0a\u9650",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
        "configs/42_effective_score_action_cap.yaml": {
            "output_dir": "results/42_\u8bca\u65ad_\u6709\u6548\u4e8b\u4ef6\u5206\u6570_\u96c6\u4e2d\u5ea6\u4e0a\u9650",
            "state_cols": ["effective_news_impact"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
        "configs/43_coverage_pattern_only_action_cap.yaml": {
            "output_dir": "results/43_\u8bca\u65ad_\u4ec5\u8986\u76d6\u6a21\u5f0f_\u96c6\u4e2d\u5ea6\u4e0a\u9650",
            "state_cols": ["confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
        "configs/44_reliability_gated_score_action_cap.yaml": {
            "output_dir": "results/44_\u4e3b\u8def\u7ebf_ReliabilityGate\u5f71\u54cd\u5206\u6570_\u96c6\u4e2d\u5ea6\u4e0a\u9650",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
        "configs/44a_reliability_gate_shuffle_date.yaml": {
            "output_dir": "results/44a_\u8d1f\u63a7_ReliabilityGate\u6253\u4e71\u65e5\u671f",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
        "configs/44b_reliability_gate_shuffle_ticker.yaml": {
            "output_dir": "results/44b_\u8d1f\u63a7_ReliabilityGate\u6253\u4e71\u80a1\u7968",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
        "configs/44c_reliability_gate_random_score.yaml": {
            "output_dir": "results/44c_\u8d1f\u63a7_ReliabilityGate\u968f\u673a\u5206\u6570",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
        "configs/44d_reliability_gate_shuffle_no_news_mask.yaml": {
            "output_dir": "results/44d_\u8d1f\u63a7_ReliabilityGate\u6253\u4e71\u65e0\u65b0\u95fb\u63a9\u7801",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
    }
    for config_path, spec in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["system"]["seed"] == 42
        assert config["system"]["device"] == "cpu"
        assert config["system"]["processed_data_dir"] == "data/processed/news_covered_18_5"
        assert config["env"]["train_start_date"] == "2018-05-21"
        assert config["env"]["train_end_date"] == "2021-12-31"
        assert config["env"]["test_start_date"] == "2022-01-01"
        assert config["env"]["test_end_date"] == "2023-12-18"
        assert config["env"]["transaction_cost_pct"] == 0.0005
        assert config["env"]["max_existing_weight"] == 0.35
        assert config["env"]["ppo_action_includes_kappa"] is False
        assert config["interaction"]["kappa"] == 0.1
        assert config["agent1"]["total_episodes"] == 500
        assert config["llm"]["include_existing_state"] is False
        assert config["llm"]["include_extended_state"] is True
        assert config["llm"]["enable_ppo_modulation"] is False
        assert config["llm"]["dqn_reward_eta"] == 0.0
        assert config["llm"]["state_cols"] == spec["state_cols"]
        assert config["llm"]["dqn_q_bias_beta"] == spec["beta"]
        assert config["llm"]["dqn_prior_min_confidence"] == spec["min_confidence"]
        assert config["llm"]["dqn_prior_min_relevance"] == spec["min_relevance"]
        assert config["system"]["output_dir"] == spec["output_dir"]


def test_phase33_dynamic_kappa_configs_load_and_validate():
    expected = {
        "configs/46_score_only_dynamic_kappa.yaml": {
            "output_dir": "results/46_score_only_dynamic_kappa_gpu",
            "device": "cuda:0",
            "state_cols": ["news_impact_score"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
        "configs/47_effective_score_dynamic_kappa.yaml": {
            "output_dir": "results/47_effective_score_dynamic_kappa_gpu",
            "device": "cuda:1",
            "state_cols": ["effective_news_impact"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
        "configs/48_reliability_evidence_dynamic_kappa.yaml": {
            "output_dir": "results/48_reliability_evidence_dynamic_kappa_gpu",
            "device": "cuda:2",
            "state_cols": ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.02,
            "min_confidence": 0.6,
            "min_relevance": 0.7,
        },
        "configs/49_coverage_pattern_dynamic_kappa.yaml": {
            "output_dir": "results/49_coverage_pattern_dynamic_kappa_gpu",
            "device": "cuda:0",
            "state_cols": ["confidence", "ticker_relevance", "no_news_mask", "days_since_last_news"],
            "beta": 0.0,
            "min_confidence": 0.4,
            "min_relevance": 0.5,
        },
    }
    for config_path, spec in expected.items():
        config = load_config(config_path, base_dir=PROJECT_ROOT)
        validate_config(config)
        assert config["system"]["seed"] == 42
        assert config["system"]["device"] == spec["device"]
        assert config["system"]["processed_data_dir"] == "data/processed/news_covered_18_5"
        assert config["env"]["train_start_date"] == "2018-05-21"
        assert config["env"]["train_end_date"] == "2021-12-31"
        assert config["env"]["test_start_date"] == "2022-01-01"
        assert config["env"]["test_end_date"] == "2023-12-18"
        assert config["env"]["transaction_cost_pct"] == 0.0005
        assert config["env"]["max_existing_weight"] == 0.35
        assert config["env"]["ppo_action_includes_kappa"] is False
        assert config["interaction"]["kappa"] == 0.1
        assert config["interaction"]["kappa_mode"] == "evidence_conditioned"
        assert config["interaction"]["kappa_min"] == 0.0
        assert config["interaction"]["kappa_max"] == 0.15
        assert config["interaction"]["kappa_alpha"] == 3.0
        assert config["interaction"]["kappa_beta"] == 1.0
        assert config["interaction"]["kappa_gamma"] == 2.0
        assert config["agent1"]["total_episodes"] == 500
        assert config["llm"]["include_existing_state"] is False
        assert config["llm"]["include_extended_state"] is True
        assert config["llm"]["enable_ppo_modulation"] is False
        assert config["llm"]["dqn_reward_eta"] == 0.0
        assert config["llm"]["state_cols"] == spec["state_cols"]
        assert config["llm"]["dqn_q_bias_beta"] == spec["beta"]
        assert config["llm"]["dqn_prior_min_confidence"] == spec["min_confidence"]
        assert config["llm"]["dqn_prior_min_relevance"] == spec["min_relevance"]
        assert config["system"]["output_dir"] == spec["output_dir"]
