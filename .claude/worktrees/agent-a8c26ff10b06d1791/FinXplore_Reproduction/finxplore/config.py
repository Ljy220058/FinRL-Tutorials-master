"""FinXplore 实验配置与路径工具。

这个文件只负责“从哪里读配置、输出写到哪里、配置是否完整”。
训练逻辑不放在这里，方便初学者先把项目路径和 YAML 配置关系看清楚。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


# 项目根目录固定为 FinXplore_Reproduction，用于把相对路径统一解析到仓库内。
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """把配置中的路径解析为绝对路径。

    YAML 里通常写相对路径，例如 ``results/02_快速验证_不使用大语言模型``。
    这里统一补上项目根目录，避免从不同工作目录运行脚本时找错文件。
    """
    path = Path(path)
    if path.is_absolute():
        # 用户已经给了完整路径时不再拼接项目根目录，避免路径重复。
        return path
    # base_dir 主要给测试或脚本调用使用；默认情况下统一从 PROJECT_ROOT 出发。
    return (base_dir or PROJECT_ROOT) / path


def load_config(config_path: str | Path, base_dir: Path | None = None) -> dict[str, Any]:
    """读取 YAML 实验配置，返回普通字典供后续模块使用。

    你可以把 config 理解成实验的“说明书”：股票池、日期、PPO/DQN 参数、
    输出目录都在里面。后续模块只读这个字典，不需要知道 YAML 文件细节。
    """
    resolved = resolve_project_path(config_path, base_dir=base_dir)
    with resolved.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_output_dir(config: dict[str, Any], base_dir: Path | None = None) -> Path:
    """根据 ``system.output_dir`` 找到本次实验的输出目录。

    例如 smoke 配置会输出到 ``results/02_快速验证_不使用大语言模型``。
    训练报告、测试报告、图表和 CSV 都会写到这个目录下。
    """
    return resolve_project_path(config["system"]["output_dir"], base_dir=base_dir)


def validate_config(config: dict[str, Any]) -> None:
    """检查实验运行所需的最小配置项。

    这里做的是轻量级防错：保证训练、环境、股票池、交互参数都存在。
    参数取值是否完全符合论文设置，由具体配置文件和后续实验审查负责。
    """
    required_sections = ["env", "universe", "agent1", "agent2", "interaction", "system"]
    # 先检查一级模块是否齐全；缺一级模块时，后面访问 config["env"] 会直接崩。
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    env_required = [
        "start_date",
        "end_date",
        "train_start_date",
        "train_end_date",
        "test_start_date",
        "test_end_date",
        "window_size",
        "transaction_cost_pct",
    ]
    # env 是训练/测试时间、窗口长度和交易成本的来源，是环境构建的最低要求。
    missing_env = [key for key in env_required if key not in config["env"]]
    if missing_env:
        raise ValueError(f"Missing env config keys: {missing_env}")

    # existing 是 PPO 管理的资产池；extended 是 DQN 探索的候选资产池。
    if not config["universe"].get("existing"):
        raise ValueError("Config universe.existing must contain at least one ticker")
    if not config["universe"].get("extended"):
        raise ValueError("Config universe.extended must contain at least one ticker")
    encoder_cfg = config.get("encoder", {}) or {}
    encoder_type = encoder_cfg.get("type")
    if encoder_type is not None:
        if encoder_type not in {"coverage_candidate", "coverage_reconfigurable", "coverage_film_candidate", "parameter_matched_mlp"}:
            raise ValueError(f"Unsupported encoder.type={encoder_type!r}")
        if int(encoder_cfg.get("output_dim", 1)) <= 0:
            raise ValueError("encoder.output_dim must be positive")
        llm_cfg = config.get("llm", {}) or {}
        llm_state_cols = encoder_cfg.get("llm_state_cols", llm_cfg.get("state_cols", []))
        if not llm_state_cols:
            raise ValueError("coverage-aware encoder requires llm state columns")
        for aggregation_key in ("ppo_aggregation", "dqn_aggregation"):
            if aggregation_key in encoder_cfg and encoder_cfg[aggregation_key] not in {"mean", "flatten"}:
                raise ValueError(f"Unsupported encoder.{aggregation_key}={encoder_cfg[aggregation_key]!r}")
