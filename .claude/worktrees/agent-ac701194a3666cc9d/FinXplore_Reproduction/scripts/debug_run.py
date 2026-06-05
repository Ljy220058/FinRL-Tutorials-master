import os
import sys
# 将项目根目录加入路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.run_pipeline import run_pipeline

if __name__ == "__main__":
    print("Directly calling run_pipeline...")
    try:
        run_pipeline("configs/paper_with_llm_test.yaml")
        print("run_pipeline finished successfully.")
    except Exception as e:
        print(f"Error during run_pipeline: {e}")
        import traceback
        traceback.print_exc()
