"""已有结果的重绘入口。

训练完成后，如果只想重新生成指标报告或图表，可以运行本脚本。
脚本会优先读取中文命名的逐步指标 CSV，并兼容历史英文文件名。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def replot_experiment(config_path: str) -> None:
    """按配置找到已有结果，并重新计算基线与图表。"""
    from finxplore.config import PROJECT_ROOT, load_config
    from finxplore.evaluation import analyze_results, compute_baselines
    from finxplore.experiment import build_dataset, split_dataset_by_date
    from finxplore.result_naming import find_metrics_file, split_dir_name

    config = load_config(config_path, base_dir=PROJECT_ROOT)
    output_dir = PROJECT_ROOT / config["system"]["output_dir"]

    dataset = build_dataset(config, PROJECT_ROOT)
    train_dataset, test_dataset = split_dataset_by_date(config, dataset)
    window_size = config["env"]["window_size"]
    warmup = max(window_size, config["interaction"].get("min_window", 60))

    for split_name, split_dataset in [("train", train_dataset), ("test", test_dataset)]:
        csv_path = find_metrics_file(output_dir, split_name)
        if csv_path is None:
            continue

        df = pd.read_csv(csv_path)
        df["date"] = split_dataset.dates[warmup : warmup + len(df)]
        baselines = compute_baselines(split_dataset, warmup, len(df), window_size)
        analyze_results(df, output_dir=output_dir / split_dir_name(split_name), baselines=baselines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replot FinXplore results")
    parser.add_argument("--config", type=str, default="configs/icaif_paper_no_llm.yaml")
    args = parser.parse_args()
    replot_experiment(args.config)
