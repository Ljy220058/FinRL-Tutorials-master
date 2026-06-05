import pandas as pd
import os
import csv

# Fix the field size limit error that happens when scanning massive raw CSVs
try:
    csv.field_size_limit(10 ** 9)
except OverflowError:
    csv.field_size_limit(2 ** 31 - 1)

def main():
    missing_tickers = ["JPM", "PG", "UNH", "HD", "MA", "JNJ"]
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_csv = os.path.join(os.path.dirname(script_dir), "..", "..", "Documents", "trae_projects", "nasdaq_exteral_data.csv")
    
    if not os.path.exists(raw_csv):
        # Fallback to the same directory if the relative path above is wrong
        raw_csv = os.path.join(script_dir, "nasdaq_exteral_data.csv")
        if not os.path.exists(raw_csv):
            # Try one more likely location based on previous context
            raw_csv = r"C:\Users\26318\Documents\trae_projects\nasdaq_exteral_data.csv"
            if not os.path.exists(raw_csv):
                print(f"Error: Cannot find original raw file at {raw_csv}")
                return

    print(f"Scanning the massive original raw file: {raw_csv}")
    print(f"Looking for ANY occurrence of: {missing_tickers}")
    print("This might take a minute or two because the file is 23GB...")
    
    # We use chunksize and only read the Stock_symbol column to save memory and time
    chunk_iter = pd.read_csv(
        raw_csv, 
        usecols=["Stock_symbol"], 
        chunksize=500000, 
        on_bad_lines='skip',
        engine='python' # Using python engine as it was used in the original script for this file
    )
    
    found_tickers = set()
    rows_scanned = 0
    
    try:
        for chunk in chunk_iter:
            rows_scanned += len(chunk)
            
            # Clean up the symbols in this chunk
            if 'Stock_symbol' in chunk.columns:
                symbols = chunk['Stock_symbol'].astype(str).str.strip().str.upper()
                
                # Check if any missing ticker is in this chunk
                for ticker in missing_tickers:
                    if ticker not in found_tickers and (symbols == ticker).any():
                        found_tickers.add(ticker)
                        print(f"  -> FOUND '{ticker}' at around row {rows_scanned}!")
            
            # If we found all of them, we can stop early
            if len(found_tickers) == len(missing_tickers):
                print("Found all missing tickers! Stopping scan early.")
                break
                
            if rows_scanned % 5000000 == 0:
                print(f"  Scanned {rows_scanned} rows... Still looking.")
                
    except Exception as e:
        print(f"Error during scanning: {e}")
        
    print("\n--- SCAN COMPLETE ---")
    print(f"Total rows scanned: {rows_scanned}")
    
    still_missing = set(missing_tickers) - found_tickers
    
    if still_missing:
        print(f"\nCONCLUSION: The following tickers are TRULY MISSING from the original raw dataset: {still_missing}")
        print("This means the cleaning script didn't delete them; they simply never existed in the source data.")
    else:
        print("\nCONCLUSION: All tickers were found in the original raw dataset.")
        print("This means our cleaning script or filtering script accidentally dropped them.")

if __name__ == '__main__':
    main()