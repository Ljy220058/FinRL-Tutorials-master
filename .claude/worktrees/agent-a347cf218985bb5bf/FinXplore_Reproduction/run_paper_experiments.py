import subprocess
import sys
import os

# 获取当前脚本所在目录作为工作目录
WORK_DIR = os.path.dirname(os.path.abspath(__file__))

def run_experiment(config_path):
    print("\n" + "="*50)
    print(f"STARTING EXPERIMENT: {config_path}")
    print("="*50 + "\n")
    
    # 运行 Pipeline，包含训练和测试
    subprocess.run(
        [sys.executable, "scripts/run_pipeline.py", "--config", config_path], 
        cwd=WORK_DIR
    )
    print(f"\nFINISHED EXPERIMENT: {config_path}\n")

if __name__ == "__main__":
    # 1. 运行不加情感的训练对比 (No LLM)
    # run_experiment("configs/paper_no_llm.yaml")
    
    # 2. 运行加入情感的训练对比 (With LLM)
    run_experiment("configs/paper_with_llm.yaml")
    
    print("\nAll paper experiments completed. Check the 'results/' directory for reports and charts.")
