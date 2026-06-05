"""Build a news-covered FinXplore dataset without overwriting the paper cache.

Outputs:
- configs/icaif_news_covered_no_llm.yaml
- data/processed/news_covered_18_5/existing_universe.csv
- data/processed/news_covered_18_5/extended_universe.csv
- data/processed/news_covered_18_5/market_panel_18_5.csv
- data/processed/news_covered_18_5/nasdaq_news_event_index.csv
- data/processed/news_covered_18_5/nasdaq_news_daily_aggregates.csv
- data/processed/news_covered_18_5/nasdaq_news_state_panel.csv
- data/processed/news_covered_18_5/llm_scoring_input.csv
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finxplore.config import PROJECT_ROOT, load_config  # noqa: E402
from finxplore.data import FinXploreDataLoader  # noqa: E402


DEFAULT_NEWS_PATH = (
    PROJECT_ROOT.parent
    / "FinRL_Contest_2025-main"
    / "FinRL_Contest_2025-main"
    / "Task_1_FinRL_DeepSeek_Stock"
    / "clean_nasdaq_exteral_data.csv"
)

KNOWN_ETFS = {
    "SPY",
    "QQQ",
    "DIA",
    "IWM",
    "GLD",
    "SLV",
    "USO",
    "UNG",
    "CPER",
    "TLT",
    "IEF",
    "HYG",
    "LQD",
    "XLE",
    "XLK",
    "XLV",
    "XLF",
    "XLY",
    "XLP",
    "XLU",
    "XLI",
    "XLB",
    "XLRE",
    "XLC",
    "VTI",
    "VOO",
    "EEM",
    "EFA",
    "VEA",
    "VWO",
}

PRICE_SYMBOL_CAUTION = {"BRK"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a news-covered 18+5 FinXplore dataset.")
    parser.add_argument("--news-path", type=Path, default=DEFAULT_NEWS_PATH)
    parser.add_argument("--base-config", default="configs/icaif_paper_no_llm.yaml")
    parser.add_argument("--config-out", type=Path, default=PROJECT_ROOT / "configs" / "icaif_news_covered_no_llm.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "news_covered_18_5")
    parser.add_argument("--audit-dir", type=Path, default=PROJECT_ROOT.parent / "reports" / "data_audit" / "news_covered_18_5")
    parser.add_argument("--start-date", default="2016-12-12")
    parser.add_argument("--end-date", default="2023-12-18")
    parser.add_argument("--train-start-date", default="2017-01-01")
    parser.add_argument("--train-end-date", default="2021-12-31")
    parser.add_argument("--test-start-date", default="2022-01-01")
    parser.add_argument("--test-end-date", default="2023-12-18")
    parser.add_argument("--existing-count", type=int, default=18)
    parser.add_argument("--extended-count", type=int, default=5)
    parser.add_argument("--existing-min-coverage", type=float, default=0.80)
    parser.add_argument("--extended-min-coverage", type=float, default=0.60)
    parser.add_argument("--max-llm-summaries-per-day", type=int, default=3)
    parser.add_argument("--max-summary-chars", type=int, default=800)
    return parser.parse_args()


def normalize_news(news_path: Path) -> pd.DataFrame:
    if not news_path.exists():
        raise FileNotFoundError(f"News file not found: {news_path}")
    df = pd.read_csv(news_path, usecols=["Date", "Stock_symbol", "Lsa_summary"])
    df["raw_news_date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    df["tic"] = df["Stock_symbol"].astype(str).str.strip().str.upper()
    df["lsa_summary"] = df["Lsa_summary"].fillna("").astype(str).str.strip()
    df = df.dropna(subset=["raw_news_date"])
    df = df[df["tic"].str.len() > 0].copy()
    return df[["raw_news_date", "tic", "lsa_summary"]]


def load_reference_calendar(start: pd.Timestamp, end: pd.Timestamp) -> pd.Index:
    existing_path = PROJECT_ROOT / "data" / "processed" / "existing_universe.csv"
    extended_path = PROJECT_ROOT / "data" / "processed" / "extended_universe.csv"
    if existing_path.exists() and extended_path.exists():
        existing_dates = pd.to_datetime(pd.read_csv(existing_path, usecols=["date"])["date"]).dt.normalize()
        extended_dates = pd.to_datetime(pd.read_csv(extended_path, usecols=["date"])["date"]).dt.normalize()
        common_dates = pd.Index(sorted(set(existing_dates) & set(extended_dates)))
        common_dates = common_dates[(common_dates >= start) & (common_dates <= end)]
        if len(common_dates) > 0:
            return common_dates
    return pd.date_range(start, end, freq="B")


def map_news_to_trade_dates(news_df: pd.DataFrame, trade_dates: pd.Index) -> pd.DataFrame:
    left = pd.DataFrame({"raw_news_date": sorted(news_df["raw_news_date"].dropna().unique())})
    right = pd.DataFrame({"mapped_trade_date": trade_dates})
    mapped = pd.merge_asof(left, right, left_on="raw_news_date", right_on="mapped_trade_date", direction="forward")
    mapped_news = news_df.merge(mapped, on="raw_news_date", how="left").dropna(subset=["mapped_trade_date"])
    return mapped_news


def ticker_kind(tic: str) -> str:
    if tic in KNOWN_ETFS:
        return "extended_like"
    if re.fullmatch(r"[A-Z]{1,5}", tic):
        return "existing_like"
    return "other"


def coverage_by_ticker(mapped_news: pd.DataFrame, denominator: int) -> pd.DataFrame:
    coverage = (
        mapped_news.groupby("tic")
        .agg(
            window_articles=("mapped_trade_date", "size"),
            mapped_news_trade_days=("mapped_trade_date", "nunique"),
            first_mapped_trade_date=("mapped_trade_date", "min"),
            last_mapped_trade_date=("mapped_trade_date", "max"),
        )
        .reset_index()
    )
    coverage["mapped_trade_day_coverage_ratio"] = coverage["mapped_news_trade_days"] / denominator
    coverage["ticker_kind"] = coverage["tic"].map(ticker_kind)
    coverage["price_symbol_caution"] = coverage["tic"].isin(PRICE_SYMBOL_CAUTION)
    coverage = coverage.sort_values(
        ["mapped_news_trade_days", "window_articles"],
        ascending=False,
    ).reset_index(drop=True)
    return coverage


def select_universe(
    coverage: pd.DataFrame,
    existing_count: int,
    extended_count: int,
    existing_min_coverage: float,
    extended_min_coverage: float,
) -> tuple[list[str], list[str], pd.DataFrame]:
    existing = coverage[
        (coverage["ticker_kind"] == "existing_like")
        & (~coverage["price_symbol_caution"])
        & (coverage["mapped_trade_day_coverage_ratio"] >= existing_min_coverage)
    ].head(existing_count)
    extended = coverage[
        (coverage["ticker_kind"] == "extended_like")
        & (coverage["mapped_trade_day_coverage_ratio"] >= extended_min_coverage)
    ].head(extended_count)

    if len(existing) < existing_count:
        raise ValueError(f"Only found {len(existing)} existing candidates; need {existing_count}.")
    if len(extended) < extended_count:
        raise ValueError(f"Only found {len(extended)} extended candidates; need {extended_count}.")

    selected = pd.concat(
        [
            existing.assign(universe_role="existing"),
            extended.assign(universe_role="extended"),
        ],
        ignore_index=True,
    )
    return existing["tic"].tolist(), extended["tic"].tolist(), selected


def build_config(args: argparse.Namespace, existing: list[str], extended: list[str]) -> dict[str, Any]:
    config = load_config(args.base_config, base_dir=PROJECT_ROOT)
    config["project_name"] = "05_新闻覆盖基线_不使用大语言模型"
    config["env"]["start_date"] = args.start_date
    config["env"]["end_date"] = args.end_date
    config["env"]["train_start_date"] = args.train_start_date
    config["env"]["train_end_date"] = args.train_end_date
    config["env"]["test_start_date"] = args.test_start_date
    config["env"]["test_end_date"] = args.test_end_date
    config["universe"]["existing"] = existing
    config["universe"]["extended"] = extended
    config["llm"] = {"enabled": False}
    config["system"]["output_dir"] = "results/05_新闻覆盖基线_不使用大语言模型"
    config["system"]["market_data_source"] = "nasdaq"
    config["system"]["processed_data_dir"] = "data/processed/news_covered_18_5"
    return config


def write_config(config: dict[str, Any], config_out: Path) -> None:
    config_out.parent.mkdir(parents=True, exist_ok=True)
    with config_out.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)


def validate_market_panel(existing_df: pd.DataFrame, extended_df: pd.DataFrame, existing: list[str], extended: list[str]) -> pd.Index:
    for name, frame, tickers in [("existing", existing_df, existing), ("extended", extended_df, extended)]:
        actual = set(frame["tic"].unique())
        missing = sorted(set(tickers) - actual)
        if missing:
            raise ValueError(f"{name} market panel missing tickers: {missing}")
        duplicate_count = int(frame.duplicated(["date", "tic"]).sum())
        if duplicate_count:
            raise ValueError(f"{name} market panel has duplicate rows: {duplicate_count}")
        counts = frame.groupby("tic")["date"].nunique()
        if counts.nunique() != 1:
            raise ValueError(f"{name} market panel is not rectangular: {counts.to_dict()}")
    common_dates = pd.Index(sorted(set(existing_df["date"]) & set(extended_df["date"])))
    if len(common_dates) == 0:
        raise ValueError("No common market dates after building news-covered dataset.")
    return pd.to_datetime(common_dates).normalize()


def compact_summaries(values: pd.Series, max_items: int, max_chars: int) -> str:
    summaries = [str(value).strip() for value in values if str(value).strip()]
    text = " || ".join(summaries[:max_items])
    return text[:max_chars]


def build_news_outputs(
    mapped_news: pd.DataFrame,
    selected_tickers: list[str],
    market_dates: pd.Index,
    output_dir: Path,
    max_llm_summaries_per_day: int,
    max_summary_chars: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected_news = mapped_news[mapped_news["tic"].isin(selected_tickers)].copy()
    selected_news = selected_news[selected_news["mapped_trade_date"].isin(market_dates)].copy()
    selected_news["date"] = selected_news["mapped_trade_date"].dt.strftime("%Y-%m-%d")
    selected_news["raw_news_date"] = selected_news["raw_news_date"].dt.strftime("%Y-%m-%d")
    event_index = selected_news[["date", "raw_news_date", "tic", "lsa_summary"]].sort_values(["date", "tic"])

    daily = (
        selected_news.groupby(["mapped_trade_date", "tic"])
        .agg(
            news_count=("lsa_summary", "size"),
            summaries_for_llm=(
                "lsa_summary",
                lambda x: compact_summaries(x, max_llm_summaries_per_day, max_summary_chars),
            ),
        )
        .reset_index()
    )
    daily["date"] = daily["mapped_trade_date"].dt.strftime("%Y-%m-%d")
    daily = daily[["date", "tic", "news_count", "summaries_for_llm"]].sort_values(["date", "tic"])

    grid = pd.MultiIndex.from_product(
        [pd.to_datetime(market_dates).strftime("%Y-%m-%d"), selected_tickers],
        names=["date", "tic"],
    ).to_frame(index=False)
    state_panel = grid.merge(daily[["date", "tic", "news_count"]], on=["date", "tic"], how="left")
    state_panel["news_count"] = state_panel["news_count"].fillna(0).astype(int)
    state_panel["has_news"] = (state_panel["news_count"] > 0).astype(int)
    state_panel["signal_missing_mask"] = (state_panel["news_count"] == 0).astype(int)
    state_panel["source"] = "nasdaq_external_clean"

    event_index.to_csv(output_dir / "nasdaq_news_event_index.csv", index=False, encoding="utf-8-sig")
    daily.to_csv(output_dir / "nasdaq_news_daily_aggregates.csv", index=False, encoding="utf-8-sig")
    state_panel.to_csv(output_dir / "nasdaq_news_state_panel.csv", index=False, encoding="utf-8-sig")
    daily[daily["news_count"] > 0].to_csv(output_dir / "llm_scoring_input.csv", index=False, encoding="utf-8-sig")
    return event_index, daily, state_panel


def write_audit(
    audit_dir: Path,
    coverage: pd.DataFrame,
    selected: pd.DataFrame,
    state_panel: pd.DataFrame,
    event_index: pd.DataFrame,
    config: dict[str, Any],
    market_dates: pd.Index,
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(audit_dir / "all_ticker_news_coverage.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(audit_dir / "selected_universe_news_coverage.csv", index=False, encoding="utf-8-sig")

    by_ticker = (
        state_panel.groupby("tic")
        .agg(
            market_days=("date", "size"),
            news_days=("has_news", "sum"),
            total_news_items=("news_count", "sum"),
            missing_days=("signal_missing_mask", "sum"),
        )
        .reset_index()
    )
    by_ticker["coverage_ratio"] = by_ticker["news_days"] / by_ticker["market_days"]
    by_ticker.to_csv(audit_dir / "selected_news_coverage_by_ticker.csv", index=False, encoding="utf-8-sig")

    by_date = (
        state_panel.groupby("date")
        .agg(
            total_tickers=("tic", "size"),
            tickers_with_news=("has_news", "sum"),
            total_news_items=("news_count", "sum"),
        )
        .reset_index()
    )
    by_date["coverage_ratio"] = by_date["tickers_with_news"] / by_date["total_tickers"]
    by_date.to_csv(audit_dir / "selected_news_coverage_by_date.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "project_name": config["project_name"],
        "existing": config["universe"]["existing"],
        "extended": config["universe"]["extended"],
        "start_date": str(pd.to_datetime(market_dates.min()).date()),
        "end_date": str(pd.to_datetime(market_dates.max()).date()),
        "market_days": int(len(market_dates)),
        "news_event_rows": int(len(event_index)),
        "state_panel_rows": int(len(state_panel)),
    }
    (audit_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(args.start_date)
    end = pd.Timestamp(args.end_date)
    reference_calendar = load_reference_calendar(start, end)
    news_df = normalize_news(args.news_path)
    mapped_news = map_news_to_trade_dates(news_df, reference_calendar)
    mapped_news = mapped_news[
        (mapped_news["mapped_trade_date"] >= start) & (mapped_news["mapped_trade_date"] <= end)
    ].copy()

    coverage = coverage_by_ticker(mapped_news, denominator=len(reference_calendar))
    existing, extended, selected = select_universe(
        coverage,
        existing_count=args.existing_count,
        extended_count=args.extended_count,
        existing_min_coverage=args.existing_min_coverage,
        extended_min_coverage=args.extended_min_coverage,
    )
    selected_tickers = existing + extended

    config = build_config(args, existing, extended)
    write_config(config, args.config_out)

    loader = FinXploreDataLoader(config, project_root=PROJECT_ROOT)
    existing_df, extended_df = loader.fetch_and_process_data(save_dir=args.output_dir)
    market_dates = validate_market_panel(existing_df, extended_df, existing, extended)

    market_panel = pd.concat(
        [
            existing_df.assign(universe_role="existing"),
            extended_df.assign(universe_role="extended"),
        ],
        ignore_index=True,
    ).sort_values(["date", "tic"])
    market_panel.to_csv(args.output_dir / "market_panel_18_5.csv", index=False, encoding="utf-8-sig")

    (args.output_dir / "selected_universe.json").write_text(
        json.dumps({"existing": existing, "extended": extended}, indent=2),
        encoding="utf-8",
    )
    selected.to_csv(args.output_dir / "selected_universe_news_coverage.csv", index=False, encoding="utf-8-sig")

    event_index, daily, state_panel = build_news_outputs(
        mapped_news,
        selected_tickers=selected_tickers,
        market_dates=market_dates,
        output_dir=args.output_dir,
        max_llm_summaries_per_day=args.max_llm_summaries_per_day,
        max_summary_chars=args.max_summary_chars,
    )
    write_audit(args.audit_dir, coverage, selected, state_panel, event_index, config, market_dates)

    print("News-covered dataset built.")
    print(f"existing ({len(existing)}): {existing}")
    print(f"extended ({len(extended)}): {extended}")
    print(f"market dates: {market_dates.min().date()} -> {market_dates.max().date()} ({len(market_dates)} days)")
    print(f"market rows: existing={len(existing_df)}, extended={len(extended_df)}")
    print(f"news events: {len(event_index)}")
    print(f"news daily rows with text: {len(daily)}")
    print(f"state panel rows: {len(state_panel)}")
    print(f"config: {args.config_out}")
    print(f"output_dir: {args.output_dir}")
    print(f"audit_dir: {args.audit_dir}")


if __name__ == "__main__":
    main()
