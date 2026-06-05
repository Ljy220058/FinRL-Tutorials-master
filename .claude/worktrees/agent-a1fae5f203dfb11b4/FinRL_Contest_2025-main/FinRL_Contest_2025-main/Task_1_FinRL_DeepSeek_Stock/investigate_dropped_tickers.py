import pandas as pd
import os
import csv

try:
    csv.field_size_limit(10 ** 9)
except OverflowError:
    csv.field_size_limit(2 ** 31 - 1)


def resolve_raw_csv(script_dir):
    candidates = [
        r"C:\Users\26318\Documents\trae_projects\nasdaq_exteral_data.csv",
        os.path.join(script_dir, "nasdaq_exteral_data.csv"),
        os.path.join(os.path.dirname(script_dir), "nasdaq_exteral_data.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Cannot find nasdaq_exteral_data.csv")


def main():
    missing_tickers = ["JPM", "PG", "UNH", "HD", "MA", "JNJ"]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_csv = resolve_raw_csv(script_dir)

    header = pd.read_csv(raw_csv, nrows=0, engine="python")
    source_cols = list(header.columns)
    candidate_text_cols = ["Lsa_summary", "Summary", "Title", "News", "Text", "Content", "Article"]
    text_cols = [c for c in candidate_text_cols if c in source_cols]
    use_cols = [c for c in ["Date", "Stock_symbol"] + text_cols if c in source_cols]

    print(f"Investigating {missing_tickers}")
    print(f"Raw file: {raw_csv}")
    print(f"Detected text columns: {text_cols}")

    stats = {t: {"rows": 0, "lsa_notna": 0, "any_text_notna": 0, "sampled": 0} for t in missing_tickers}

    chunk_iter = pd.read_csv(raw_csv, usecols=use_cols, chunksize=200000, on_bad_lines="skip", engine="python")

    for chunk in chunk_iter:
        if "Stock_symbol" not in chunk.columns:
            continue
        symbols = chunk["Stock_symbol"].astype(str).str.strip().str.upper()

        for ticker in missing_tickers:
            mask = symbols == ticker
            if not mask.any():
                continue

            sub = chunk.loc[mask].copy()
            stats[ticker]["rows"] += len(sub)

            if "Lsa_summary" in sub.columns:
                lsa_ok = sub["Lsa_summary"].notna() & (sub["Lsa_summary"].astype(str).str.strip() != "")
                stats[ticker]["lsa_notna"] += int(lsa_ok.sum())

            if text_cols:
                any_text_ok = sub[text_cols].notna().any(axis=1)
                stats[ticker]["any_text_notna"] += int(any_text_ok.sum())

            need = 3 - stats[ticker]["sampled"]
            if need > 0:
                for _, row in sub.head(need).iterrows():
                    preview = str(row.get("Lsa_summary", ""))[:100]
                    print(f"\n--- {ticker} sample ---")
                    print(f"Date: '{row.get('Date', '')}'")
                    print(f"Lsa_summary: '{preview}...'")
                    stats[ticker]["sampled"] += 1

    print("\n=== DIAGNOSTIC SUMMARY ===")
    for t in missing_tickers:
        s = stats[t]
        print(
            f"{t}: rows={s['rows']}, lsa_notna={s['lsa_notna']}, any_text_notna={s['any_text_notna']}"
        )


if __name__ == "__main__":
    main()