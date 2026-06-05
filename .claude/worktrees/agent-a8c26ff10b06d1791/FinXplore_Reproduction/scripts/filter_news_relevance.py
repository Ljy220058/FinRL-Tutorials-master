"""Filter news events to the current news-covered 18+5 universe by ticker relevance.

This script does not replace the selected universe and does not delete the raw
news files. It creates relevance-filtered copies that can be used for LLM
scoring.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finxplore.config import PROJECT_ROOT  # noqa: E402


ALIASES = {
    "T": ["AT&T", "AT & T", "ATT Inc", "WarnerMedia", "DirecTV", "telecom giant AT&T"],
    "CVX": ["Chevron", "Chevron Corporation", "Chevron Corp"],
    "BABA": ["Alibaba", "Alibaba Group", "Tmall", "Taobao", "Ant Financial", "Ant Group", "Youku"],
    "AMD": ["AMD", "Advanced Micro Devices", "Ryzen", "Radeon", "EPYC"],
    "GS": ["Goldman Sachs", "Goldman", "Goldman Sachs Group"],
    "WFC": ["Wells Fargo", "Wells Fargo & Co", "Wells Fargo Bank"],
    "GE": ["General Electric", "GE ", "GE's", "GE Aviation", "GE Healthcare", "GE Power"],
    "SBUX": ["Starbucks", "Starbucks Corporation"],
    "V": ["Visa", "Visa Inc", "VisaNet"],
    "NKE": ["Nike", "NIKE", "Nike Inc"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke", "The Coca-Cola Company"],
    "MRK": ["Merck", "Merck & Co", "Keytruda"],
    "PYPL": ["PayPal", "PayPal Holdings", "Venmo", "Braintree"],
    "COST": ["Costco", "Costco Wholesale"],
    "CMCSA": ["Comcast", "NBCUniversal", "NBC Universal", "Xfinity"],
    "ABBV": ["AbbVie", "Humira", "Rinvoq", "Skyrizi"],
    "AAL": ["American Airlines", "American Airlines Group", "AAdvantage"],
    "INTC": ["Intel", "Intel Corporation", "Intel Corp", "Xeon"],
    "QQQ": ["QQQ", "Invesco QQQ", "Nasdaq 100", "Nasdaq-100", "NASDAQ 100"],
    "XLF": ["XLF", "Financial Select Sector", "financial sector", "banks", "bank stocks"],
    "XLE": ["XLE", "Energy Select Sector", "energy sector", "oil stocks", "energy stocks"],
    "USO": ["USO", "United States Oil Fund", "crude oil", "oil prices", "WTI", "West Texas Intermediate"],
    "GLD": ["GLD", "SPDR Gold", "gold prices", "gold ETF", "bullion"],
}

AMBIGUOUS_TICKERS = {"T", "V"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter current 18+5 news by ticker relevance.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "news_covered_18_5",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "reports" / "data_audit" / "news_covered_18_5",
    )
    parser.add_argument("--max-llm-summaries-per-day", type=int, default=3)
    parser.add_argument("--max-summary-chars", type=int, default=800)
    return parser.parse_args()


def load_selected_tickers(data_dir: Path) -> list[str]:
    selected_path = data_dir / "selected_universe.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    return selected["existing"] + selected["extended"]


def match_terms(tic: str, text: str) -> list[str]:
    hits: list[str] = []
    if tic not in AMBIGUOUS_TICKERS:
        ticker_pattern = r"(?<![A-Za-z0-9])" + re.escape(tic) + r"(?![A-Za-z0-9])"
        if re.search(ticker_pattern, text):
            hits.append(tic)
    for alias in ALIASES.get(tic, []):
        if re.search(re.escape(alias.strip()), text, flags=re.IGNORECASE):
            hits.append(alias.strip())
    return list(dict.fromkeys(hits))


def compact_summaries(values: pd.Series, max_items: int, max_chars: int) -> str:
    summaries = [str(value).strip() for value in values if str(value).strip()]
    return " || ".join(summaries[:max_items])[:max_chars]


def build_filtered_outputs(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    audit_dir = args.audit_dir / "relevance_filtered"
    audit_dir.mkdir(parents=True, exist_ok=True)

    selected_tickers = load_selected_tickers(data_dir)
    event_path = data_dir / "nasdaq_news_event_index.csv"
    state_path = data_dir / "nasdaq_news_state_panel.csv"
    if not event_path.exists():
        raise FileNotFoundError(f"Missing event index: {event_path}")
    if not state_path.exists():
        raise FileNotFoundError(f"Missing state panel: {state_path}")

    events = pd.read_csv(event_path)
    events["lsa_summary"] = events["lsa_summary"].fillna("").astype(str)
    events = events[events["tic"].isin(selected_tickers)].copy()
    events["matched_terms"] = events.apply(
        lambda row: "; ".join(match_terms(str(row["tic"]), str(row["lsa_summary"]))),
        axis=1,
    )
    events["is_ticker_relevant"] = events["matched_terms"].str.len() > 0

    filtered_events = events[events["is_ticker_relevant"]].copy()
    dropped_events = events[~events["is_ticker_relevant"]].copy()

    filtered_events[["date", "raw_news_date", "tic", "matched_terms", "lsa_summary"]].to_csv(
        data_dir / "nasdaq_news_event_index_relevance_filtered.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dropped_events[["date", "raw_news_date", "tic", "lsa_summary"]].to_csv(
        audit_dir / "dropped_event_samples_full.csv",
        index=False,
        encoding="utf-8-sig",
    )

    daily = (
        filtered_events.groupby(["date", "tic"])
        .agg(
            news_count=("lsa_summary", "size"),
            matched_terms=("matched_terms", lambda x: "; ".join(sorted(set("; ".join(x).split("; "))))),
            summaries_for_llm=(
                "lsa_summary",
                lambda x: compact_summaries(x, args.max_llm_summaries_per_day, args.max_summary_chars),
            ),
        )
        .reset_index()
        .sort_values(["date", "tic"])
    )
    daily.to_csv(data_dir / "nasdaq_news_daily_aggregates_relevance_filtered.csv", index=False, encoding="utf-8-sig")
    daily[daily["news_count"] > 0][["date", "tic", "news_count", "summaries_for_llm"]].to_csv(
        data_dir / "llm_scoring_input_relevance_filtered.csv",
        index=False,
        encoding="utf-8-sig",
    )

    state = pd.read_csv(state_path)
    state = state.drop(columns=[c for c in ["news_count", "has_news", "signal_missing_mask"] if c in state.columns])
    state = state.merge(daily[["date", "tic", "news_count"]], on=["date", "tic"], how="left")
    state["news_count"] = state["news_count"].fillna(0).astype(int)
    state["has_news"] = (state["news_count"] > 0).astype(int)
    state["signal_missing_mask"] = (state["news_count"] == 0).astype(int)
    state["source"] = "nasdaq_external_clean_relevance_filtered"
    state.to_csv(data_dir / "nasdaq_news_state_panel_relevance_filtered.csv", index=False, encoding="utf-8-sig")

    by_ticker = (
        events.groupby("tic")
        .agg(
            original_event_rows=("tic", "size"),
            kept_event_rows=("is_ticker_relevant", "sum"),
            original_event_days=("date", "nunique"),
        )
        .reset_index()
    )
    kept_days = filtered_events.groupby("tic")["date"].nunique().rename("kept_event_days").reset_index()
    by_ticker = by_ticker.merge(kept_days, on="tic", how="left")
    by_ticker["kept_event_days"] = by_ticker["kept_event_days"].fillna(0).astype(int)
    by_ticker["kept_event_ratio"] = by_ticker["kept_event_rows"] / by_ticker["original_event_rows"]
    by_ticker["kept_day_ratio"] = by_ticker["kept_event_days"] / by_ticker["original_event_days"]
    by_ticker = by_ticker.sort_values("kept_event_ratio")
    by_ticker.to_csv(audit_dir / "relevance_filter_by_ticker.csv", index=False, encoding="utf-8-sig")

    dropped_events.groupby("tic", group_keys=False).head(10)[
        ["date", "raw_news_date", "tic", "lsa_summary"]
    ].to_csv(audit_dir / "dropped_event_samples_by_ticker.csv", index=False, encoding="utf-8-sig")

    summary = {
        "selected_tickers": selected_tickers,
        "original_event_rows": int(len(events)),
        "kept_event_rows": int(len(filtered_events)),
        "dropped_event_rows": int(len(dropped_events)),
        "kept_event_ratio": float(len(filtered_events) / len(events)) if len(events) else 0.0,
        "original_llm_rows": int(pd.read_csv(data_dir / "llm_scoring_input.csv").shape[0]),
        "filtered_llm_rows": int(daily.shape[0]),
        "state_panel_rows": int(state.shape[0]),
    }
    (audit_dir / "relevance_filter_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Relevance-filtered current 18+5 news files generated.")
    print(f"original events: {summary['original_event_rows']}")
    print(f"kept events: {summary['kept_event_rows']}")
    print(f"dropped events: {summary['dropped_event_rows']}")
    print(f"kept event ratio: {summary['kept_event_ratio']:.4f}")
    print(f"original LLM rows: {summary['original_llm_rows']}")
    print(f"filtered LLM rows: {summary['filtered_llm_rows']}")
    print(f"state panel rows: {summary['state_panel_rows']}")
    print(f"output dir: {data_dir}")
    print(f"audit dir: {audit_dir}")


def main() -> None:
    build_filtered_outputs(parse_args())


if __name__ == "__main__":
    main()
