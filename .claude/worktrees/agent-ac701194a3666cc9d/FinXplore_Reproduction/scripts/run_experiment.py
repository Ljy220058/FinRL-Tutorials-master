from pathlib import Path
import sys

# 允许从 scripts 目录直接运行，同时仍能导入项目根目录下的 finxplore 包。
# Path(__file__) 是当前脚本路径，parents[1] 是 FinXplore_Reproduction 根目录。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 这里不直接 import run_pipeline，而是统一走 cli，保持命令行入口只有一套解析逻辑。
from finxplore.cli import cli


if __name__ == "__main__":
    # 正式实验入口：解析 --config，然后进入 finxplore.experiment.run_pipeline。
    cli()
