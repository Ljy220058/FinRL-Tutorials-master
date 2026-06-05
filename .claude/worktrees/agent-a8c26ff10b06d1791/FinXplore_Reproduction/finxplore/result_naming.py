"""实验结果文件命名规则。

训练脚本默认生成中文文件名；读取脚本同时兼容历史英文文件名，
这样旧结果仍可重绘，新结果也更适合直接查看和整理。
"""

from __future__ import annotations

from pathlib import Path


SPLIT_DIR_NAMES = {
    "train": "训练集",
    "test": "测试集",
}

METRICS_FILENAMES = {
    "train": "训练集逐步指标.csv",
    "test": "测试集逐步指标.csv",
}

ANALYSIS_FILENAMES = {
    "report": "指标报告.md",
    "cumulative_returns": "累计收益对比图.png",
    "delta_sharpe": "边际夏普改善分布图.png",
}

LEGACY_SPLIT_DIR_NAMES = {
    "train": "train",
    "test": "test",
}

LEGACY_METRICS_FILENAMES = {
    "train": "train_metrics.csv",
    "test": "test_metrics.csv",
}

LEGACY_ANALYSIS_FILENAMES = {
    "report": "report.md",
    "cumulative_returns": "cumulative_returns_v2.png",
    "delta_sharpe": "delta_sharpe_dist_v2.png",
}

EXPERIMENT_DIR_NAMES = {
    "icaif_paper_reproduction_no_llm": "01_论文复现基线_不使用大语言模型",
    "icaif_smoke": "02_快速验证_不使用大语言模型",
    "icaif_llm_extension": "03_原始扩展对照_使用大语言模型",
    "icaif_llm_smoke": "04_快速验证_使用大语言模型",
    "icaif_news_covered_no_llm": "05_新闻覆盖基线_不使用大语言模型",
    "icaif_news_covered_smoke": "06_新闻覆盖快速验证",
    "icaif_news_covered_llm_structured": "07_新闻覆盖对照_结构化大语言模型旧接入",
    "llm_state_only_no_modulation": "08_消融_只输入事件状态_不调制权重",
    "llm_dqn_prior_only": "09_消融_只使用候选资产先验",
    "llm_safe_combined": "10_主路线_事件状态加候选资产先验",
}


def split_dir_name(split: str) -> str:
    """返回训练/测试分析子目录的中文名。"""
    return SPLIT_DIR_NAMES.get(split, split)


def metrics_filename(split: str) -> str:
    """返回逐步指标 CSV 的中文文件名。"""
    return METRICS_FILENAMES.get(split, f"{split}逐步指标.csv")


def analysis_filename(kind: str) -> str:
    """返回报告或图表的中文文件名。"""
    return ANALYSIS_FILENAMES[kind]


def experiment_dir_name(legacy_name: str) -> str:
    """返回实验结果目录的中文名。"""
    return EXPERIMENT_DIR_NAMES.get(legacy_name, legacy_name)


def find_metrics_file(results_dir: Path, split: str) -> Path | None:
    """优先查找中文 metrics 文件，找不到时回退到历史英文文件。"""
    for filename in (metrics_filename(split), LEGACY_METRICS_FILENAMES.get(split, f"{split}_metrics.csv")):
        path = results_dir / filename
        if path.exists():
            return path
    return None
