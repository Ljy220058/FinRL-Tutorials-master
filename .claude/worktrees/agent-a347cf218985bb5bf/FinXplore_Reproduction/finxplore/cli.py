"""FinXplore 命令行入口。

用户通常不会直接调用 Python 包内部函数，而是通过
``python scripts/run_experiment.py --config ...`` 进入这里。
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """定义命令行参数，目前最核心的是选择哪一个实验配置文件。"""
    parser = argparse.ArgumentParser(description="Run a FinXplore experiment")
    # --config 决定本次跑“论文复现”“LLM 扩展”还是“快速 smoke 验证”。
    parser.add_argument("--config", type=str, default="configs/icaif_paper_no_llm.yaml", help="Path to a YAML config")
    return parser


def cli() -> None:
    """解析命令行参数，并把控制权交给实验主流程。"""
    # parse_args 会把命令行里的 --config 解析成 args.config。
    args = build_parser().parse_args()
    # 延迟导入可以减少命令行帮助等轻量操作时的依赖加载成本。
    from .experiment import main

    # main 只接收配置路径；真正的训练/测试/回测都在 experiment.run_pipeline 中发生。
    main(args.config)


if __name__ == "__main__":
    cli()
