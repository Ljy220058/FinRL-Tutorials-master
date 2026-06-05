"""数据准备入口。

这个脚本只负责根据配置下载/加工/缓存数据，不训练模型。
适合在正式训练前单独确认数据量、股票池和 LLM 情绪字段是否准备好。

常用命令：
``python scripts/prepare_data.py --config configs/icaif_paper_no_llm.yaml``
如果这里只输出很少行数，通常说明股票池、日期范围、网络下载或缓存有问题。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# 让脚本无论从项目根目录还是 scripts 目录运行，都能找到 finxplore 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(config_path: str) -> None:
    """加载配置并触发数据处理流程。"""
    from finxplore.config import PROJECT_ROOT, load_config, resolve_project_path
    from finxplore.data import FinXploreDataLoader

    # prepare_data 和 run_experiment 使用同一份 YAML，因此数据准备与训练参数一致。
    config = load_config(config_path, base_dir=PROJECT_ROOT)
    loader = FinXploreDataLoader(config, project_root=PROJECT_ROOT)
    # 输出行数是最简单的数据健康检查：能快速发现下载失败或股票池为空。
    processed_data_dir = resolve_project_path(config["system"].get("processed_data_dir", "data/processed"), base_dir=PROJECT_ROOT)
    existing_df, extended_df = loader.fetch_and_process_data(save_dir=processed_data_dir)
    print(f"existing rows: {len(existing_df)}")
    print(f"extended rows: {len(extended_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare FinXplore processed data")
    # 默认准备严格论文复现数据；需要 LLM 扩展时显式传入对应 config。
    parser.add_argument("--config", type=str, default="configs/icaif_paper_no_llm.yaml")
    args = parser.parse_args()
    main(args.config)
