
import os
import sys
print("Script started!")
import pandas as pd
import numpy as np
import yaml

# 将项目根目录和 scripts 目录加入路径
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(base_dir)
sys.path.append(os.path.join(base_dir, "scripts"))

print("Importing analyze_results...")
from analyze_results import analyze_results
print("Importing run_pipeline...")
from run_pipeline import build_dataset, split_dataset_by_date, compute_baselines

def replot_experiment(config_path):
    print(f"\n>>> Re-plotting for config: {config_path}")
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        output_dir = os.path.join(base_dir, config['system']['output_dir'])
        print(f"Output directory: {output_dir}")
        
        # 加载数据集获取日期
        dataset = build_dataset(config, base_dir)
        train_dataset, test_dataset = split_dataset_by_date(config, dataset)
        
        window_size = config['env']['window_size']
        warmup = max(window_size, config['interaction'].get('min_window', 60))
        
        # 1. 处理训练结果
        train_csv = os.path.join(output_dir, "train_metrics.csv")
        if os.path.exists(train_csv):
            print(f"Processing Train: {train_csv}")
            df_train = pd.read_csv(train_csv)
            n_steps = len(df_train)
            print(f"Train n_steps: {n_steps}, warmup: {warmup}")
            train_dates = train_dataset.dates[warmup : warmup + n_steps]
            df_train['date'] = train_dates
            print("Computing baselines for train...")
            baselines_train = compute_baselines(train_dataset, warmup, n_steps, window_size)
            print("Calling analyze_results for train...")
            analyze_results(df_train, output_dir=os.path.join(output_dir, "train"), baselines=baselines_train)
            print("Train plotting done.")
        else:
            print(f"Train CSV not found: {train_csv}")
        
        # 2. 处理测试结果
        test_csv = os.path.join(output_dir, "test_metrics.csv")
        if os.path.exists(test_csv):
            print(f"Processing Test: {test_csv}")
            df_test = pd.read_csv(test_csv)
            n_steps = len(df_test)
            print(f"Test n_steps: {n_steps}, warmup: {warmup}")
            test_dates = test_dataset.dates[warmup : warmup + n_steps]
            df_test['date'] = test_dates
            print("Computing baselines for test...")
            baselines_test = compute_baselines(test_dataset, warmup, n_steps, window_size)
            print("Calling analyze_results for test...")
            analyze_results(df_test, output_dir=os.path.join(output_dir, "test"), baselines=baselines_test)
            print("Test plotting done.")
        else:
            print(f"Test CSV not found: {test_csv}")
            
    except Exception as e:
        print(f"Error processing {config_path}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    configs = [
        "configs/paper_with_llm.yaml",
        "configs/paper_no_llm.yaml"
    ]
    for cfg in configs:
        path = os.path.join(os.path.dirname(__file__), "..", cfg)
        if os.path.exists(path):
            replot_experiment(path)
        else:
            print(f"Config not found: {path}")
