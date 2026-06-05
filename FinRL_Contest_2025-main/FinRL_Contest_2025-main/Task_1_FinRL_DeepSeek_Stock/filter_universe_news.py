import pandas as pd
import os

def main():
    # Universe from FinXplore baseline.yaml
    existing = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "JPM", "V", "PG", "UNH", "HD", "MA", "LLY", "XOM", "JNJ", "AVGO", "TSLA", "MRK", "CVX"]
    extended = ["GLD", "USO", "SLV", "CPER", "UNG"]
    target_tickers = set(existing + extended)

    start_date = "2010-01-01"
    end_date = "2024-11-30"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    in_csv = os.path.join(script_dir, "clean_nasdaq_exteral_data.csv")
    out_csv = os.path.join(script_dir, "filtered_nasdaq_exteral_data.csv")

    print(f"Loading {in_csv}...")
    if not os.path.exists(in_csv):
        print("Error: clean_nasdaq_exteral_data.csv not found!")
        return

    df = pd.read_csv(in_csv, on_bad_lines='skip')
    orig_len = len(df)
    
    df['Date'] = df['Date'].astype(str)
    df['Stock_symbol'] = df['Stock_symbol'].astype(str).str.strip().str.upper()
    
    df = df[df['Stock_symbol'].isin(target_tickers)]
    df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
    
    new_len = len(df)
    print(f"Filtered rows: {orig_len} -> {new_len} rows.")
    
    df.to_csv(out_csv, index=False)
    print(f"Saved highly filtered dataset to: {out_csv}")

if __name__ == '__main__':
    main()