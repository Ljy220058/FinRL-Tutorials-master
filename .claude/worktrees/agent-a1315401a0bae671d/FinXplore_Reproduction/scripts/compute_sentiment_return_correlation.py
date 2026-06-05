"""计算 LLM 情绪分数与资产收益的相关性。

这个脚本是 LLM 扩展实验的辅助分析工具，不参与训练。
它回答的问题是：缓存的 ``llm_sentiment`` 和当日/次日收益有没有简单相关性。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def safe_corr(a: pd.Series, b: pd.Series, method: str) -> float:
    """安全计算相关系数，样本太少时返回 NaN。"""
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    mask = x.notna() & y.notna()
    if int(mask.sum()) < 3:
        return float("nan")
    return float(x[mask].corr(y[mask], method=method))


def calc_corr_block(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    """同时计算 Pearson 和 Spearman 相关性，并记录有效样本对数量。"""
    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")
    mask = x.notna() & y.notna()
    return {
        "x_col": x_col,
        "y_col": y_col,
        "n_pairs": int(mask.sum()),
        "pearson": safe_corr(x, y, "pearson"),
        "spearman": safe_corr(x, y, "spearman"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute return correlation with llm_sentiment.")
    # 默认读取 LLM 扩展示例的离线情绪文件。
    parser.add_argument("--input", default="data/processed/extended_universe_with_glm4.csv")
    # 如果提供 output-json，就把结果写入文件；否则只打印到终端。
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"date", "tic", "llm_sentiment"}
    # 相关性分析至少需要日期、ticker 和情绪分数。
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "pct_change" not in df.columns:
        if "close" not in df.columns:
            raise ValueError("Missing pct_change and close columns.")
        # 如果文件没有收益率列，就按 ticker 从 close 临时计算。
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.sort_values(["tic", "date"]).reset_index(drop=True)
        df["pct_change"] = df.groupby("tic")["close"].pct_change()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["llm_sentiment"] = pd.to_numeric(df["llm_sentiment"], errors="coerce")
    df["pct_change"] = pd.to_numeric(df["pct_change"], errors="coerce")
    df = df.dropna(subset=["date", "tic", "llm_sentiment", "pct_change"]).copy()
    df = df.sort_values(["tic", "date"]).reset_index(drop=True)
    # fwd_pct_change 是下一交易日收益，用来检查情绪是否对未来收益有线性关系。
    df["fwd_pct_change"] = df.groupby("tic")["pct_change"].shift(-1)

    result = {
        "input": args.input,
        "n_rows": int(len(df)),
        "same_day": calc_corr_block(df, "llm_sentiment", "pct_change"),
        "next_day": calc_corr_block(df, "llm_sentiment", "fwd_pct_change"),
    }
    result_text = json.dumps(result, ensure_ascii=False, indent=2)
    print(result_text)
    if args.output_json.strip():
        # 写 JSON 便于后续放进报告或实验记录。
        Path(args.output_json).write_text(result_text, encoding="utf-8")


if __name__ == "__main__":
    main()
