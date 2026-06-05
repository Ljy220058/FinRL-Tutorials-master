import pandas as pd
import os

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    in_csv = os.path.join(script_dir, "filtered_nasdaq_exteral_data.csv")

    print(f"Loading {in_csv}...")
    if not os.path.exists(in_csv):
        print("Error: filtered_nasdaq_exteral_data.csv not found!")
        return

    df = pd.read_csv(in_csv, on_bad_lines='skip')
    
    unique_tickers = df['Stock_symbol'].unique()
    ticker_counts = df['Stock_symbol'].value_counts()
    
    print(f"\nTotal unique tickers found: {len(unique_tickers)}")
    print("\nTicker breakdown (Number of news items per ticker):")
    print(ticker_counts.to_string())

if __name__ == '__main__':
    main()