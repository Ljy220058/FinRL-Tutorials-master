import subprocess
import sys
import os

# 获取当前脚本所在目录作为工作目录
WORK_DIR = os.path.dirname(os.path.abspath(__file__))

def run_experiment(config_path):
    print(f"Running {config_path}...")
    # 移除文件重定向，让输出和进度条直接打印到终端上
    subprocess.run(
        [sys.executable, "scripts/run_pipeline.py", "--config", config_path], 
        cwd=WORK_DIR
    )
    print(f"Finished {config_path}")

run_experiment("configs/baseline_no_llm.yaml")
run_experiment("configs/baseline_with_llm.yaml")
