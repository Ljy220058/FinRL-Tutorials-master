import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def safe_corr(a: pd.Series, b: pd.Series, method: str) -> float:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    mask = x.notna() & y.notna()
    if int(mask.sum()) < 3:
        return float("nan")
    return float(x[mask].corr(y[mask], method=method))


def calc_corr_block(df: pd.DataFrame, x_col: str, y_col: str) -> dict:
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
    parser = argparse.ArgumentParser(description="统计价格变化率(pct_change)与llm_sentiment的相关性")
    parser.add_argument(
        "--input",
        default=r"c:\Users\26318\Desktop\FinRL-Tutorials-master\3-Practical\FinXplore_Reproduction\data\processed\extended_universe_with_glm4.csv",
        help="输入CSV路径",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="可选：输出结果JSON路径；为空则只在终端打印",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"date", "tic", "llm_sentiment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要列: {sorted(missing)}")

    if "pct_change" not in df.columns:
        if "close" not in df.columns:
            raise ValueError("缺少 pct_change 列，且无法由 close 列回算。")
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.sort_values(["tic", "date"]).reset_index(drop=True)
        df["pct_change"] = df.groupby("tic")["close"].pct_change()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["llm_sentiment"] = pd.to_numeric(df["llm_sentiment"], errors="coerce")
    df["pct_change"] = pd.to_numeric(df["pct_change"], errors="coerce")
    df = df.dropna(subset=["date", "tic", "llm_sentiment", "pct_change"]).copy()
    df = df.sort_values(["tic", "date"]).reset_index(drop=True)

    # 次日价格变化率用于查看“今天情绪 -> 明天收益”的相关性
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
        output_path = Path(args.output_json)
        output_path.write_text(result_text, encoding="utf-8")
        print(f"json_saved -> {output_path}")


if __name__ == "__main__":
    main()
