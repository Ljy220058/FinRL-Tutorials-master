"""Build the Phase 3.3 no-news-mask negative-control panel.

Only ``no_news_mask`` is shuffled. Prices, dates, tickers, scores, confidence,
and relevance stay unchanged. The shuffle is done within each ticker and within
the train/test split, so train evidence cannot leak into test evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "news_covered_18_5"
INPUT_PANEL = DATA_DIR / "llm_scores_panel_18_5.csv"
OUTPUT_PANEL = DATA_DIR / "p0_negative_controls" / "llm_scores_panel_p0_shuffle_no_news_mask_seed42.csv"
TEST_START = pd.Timestamp("2022-01-01")
SEED = 42


def _split_name(date: pd.Timestamp) -> str:
    return "test" if date >= TEST_START else "train"


def build_panel() -> pd.DataFrame:
    panel = pd.read_csv(INPUT_PANEL, encoding="utf-8-sig")
    if "date" not in panel.columns or "tic" not in panel.columns:
        raise ValueError("Input panel must contain date and tic columns")
    if "no_news_mask" not in panel.columns:
        raise ValueError("Input panel must contain no_news_mask")

    result = panel.copy()
    dates = pd.to_datetime(result["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Input panel contains invalid dates")
    result["_split_for_shuffle"] = dates.map(_split_name)

    rng = np.random.default_rng(SEED)
    shuffled = result["no_news_mask"].copy()
    for (_, _), idx in result.groupby(["tic", "_split_for_shuffle"], sort=False).groups.items():
        idx_list = list(idx)
        values = result.loc[idx_list, "no_news_mask"].to_numpy(copy=True)
        rng.shuffle(values)
        shuffled.loc[idx_list] = values
    result["no_news_mask"] = pd.to_numeric(shuffled, errors="coerce").fillna(1.0).astype(int)

    original_counts = panel.assign(_split_for_shuffle=dates.map(_split_name)).groupby(
        ["tic", "_split_for_shuffle", "no_news_mask"]
    ).size()
    shuffled_counts = result.groupby(["tic", "_split_for_shuffle", "no_news_mask"]).size()
    if not original_counts.equals(shuffled_counts):
        raise AssertionError("Shuffled panel changed no_news_mask counts within a ticker/split")

    return result.drop(columns=["_split_for_shuffle"])


def main() -> None:
    OUTPUT_PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    panel.to_csv(OUTPUT_PANEL, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT_PANEL}")
    print(f"rows={len(panel)} no_news={int(panel['no_news_mask'].sum())}")


if __name__ == "__main__":
    main()
