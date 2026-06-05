import argparse
import csv
import os
from collections import Counter


DEFAULT_INPUT = (
    r"C:\Users\26318\Downloads\FinRL_Contest_2025-main"
    r"\FinRL_Contest_2025-main\Task_1_FinRL_DeepSeek_Stock"
    r"\clean_nasdaq_exteral_data.csv"
)


def count_symbols(input_path, symbol_column):
    counter = Counter()
    total_rows = 0
    empty_symbol_rows = 0

    with open(input_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV 文件没有表头: {input_path}")
        if symbol_column not in reader.fieldnames:
            columns = ", ".join(reader.fieldnames)
            raise ValueError(f"找不到列 {symbol_column!r}，当前列为: {columns}")

        for row in reader:
            total_rows += 1
            symbol = (row.get(symbol_column) or "").strip()
            if not symbol:
                empty_symbol_rows += 1
                continue
            counter[symbol] += 1

    return counter, total_rows, empty_symbol_rows


def write_counts(output_path, counts):
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Stock_symbol", "row_count"])
        for symbol, count in sorted(counts.items()):
            writer.writerow([symbol, count])


def print_summary(counts, total_rows, empty_symbol_rows, preview_limit, show_all):
    print(f"总记录数: {total_rows}")
    print(f"有效股票记录数: {sum(counts.values())}")
    print(f"空股票代码记录数: {empty_symbol_rows}")
    print(f"股票种类数: {len(counts)}")

    symbols = sorted(counts)
    if show_all:
        shown_symbols = symbols
    else:
        shown_symbols = symbols[:preview_limit]

    print("\n股票代码列表:")
    print(", ".join(shown_symbols) if shown_symbols else "(无)")

    if not show_all and len(symbols) > preview_limit:
        remaining = len(symbols) - preview_limit
        print(f"... 还有 {remaining} 个未显示，可加 --show-all 查看全部。")

    print("\n出现次数最多的前 20 个股票代码:")
    for symbol, count in counts.most_common(20):
        print(f"{symbol}: {count}")


def parse_args():
    parser = argparse.ArgumentParser(description="统计 NASDAQ 外部新闻数据中的股票种类。")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="输入 CSV 文件路径。")
    parser.add_argument("--symbol-column", default="Stock_symbol", help="股票代码所在列名。")
    parser.add_argument("--output", help="可选：保存每个股票代码出现次数的 CSV 路径。")
    parser.add_argument("--preview-limit", type=int, default=80, help="默认展示的股票代码数量。")
    parser.add_argument("--show-all", action="store_true", help="在终端打印全部股票代码。")
    return parser.parse_args()


def main():
    args = parse_args()
    counts, total_rows, empty_symbol_rows = count_symbols(args.input, args.symbol_column)
    print_summary(counts, total_rows, empty_symbol_rows, args.preview_limit, args.show_all)

    if args.output:
        write_counts(args.output, counts)
        print(f"\n统计结果已保存: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
