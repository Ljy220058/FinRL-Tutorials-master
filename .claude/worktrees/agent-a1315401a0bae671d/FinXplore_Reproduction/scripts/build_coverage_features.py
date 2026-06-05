"""Build a derived LLM panel with coverage-aware event features."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from finxplore.data import add_coverage_event_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="data/processed/news_covered_18_5/llm_scores_panel_18_5.csv",
        help="Input LLM score panel CSV.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/news_covered_18_5/llm_scores_panel_18_5_coverage_features.csv",
        help="Output derived panel CSV.",
    )
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--min-relevance", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    frame = pd.read_csv(input_path)
    enriched = add_coverage_event_features(
        frame,
        min_confidence=args.min_confidence,
        min_relevance=args.min_relevance,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Wrote {output_path} with {len(enriched)} rows")


if __name__ == "__main__":
    main()
