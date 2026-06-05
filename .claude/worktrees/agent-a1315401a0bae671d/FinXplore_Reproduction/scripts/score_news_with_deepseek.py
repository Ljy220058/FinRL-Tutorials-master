"""Score relevance-filtered news with DeepSeek and export FinXplore-compatible files.

The script reads the API key from DEEPSEEK_API_KEY. Do not put API keys in this
file or in command-line arguments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import request as urllib_request

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finxplore.config import PROJECT_ROOT  # noqa: E402

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None


PROMPT_VERSION = "news_impact_v3_simplified"
ALLOWED_DIRECTIONS = {-2, -1, 0, 1, 2}
ALLOWED_STRENGTHS = {0, 1, 2, 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score news with DeepSeek structured movement-impact schema.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "news_covered_18_5" / "llm_scoring_input_relevance_filtered.csv",
    )
    parser.add_argument(
        "--state-panel",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "news_covered_18_5" / "nasdaq_news_state_panel_relevance_filtered.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "news_covered_18_5",
    )
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "reports" / "data_audit" / "news_covered_18_5" / "llm_scoring",
    )
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--api-base", default="https://api.deepseek.com")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N rows for prompt validation.")
    parser.add_argument("--resume", action="store_true", help="Skip rows already cached with status=success.")
    parser.add_argument("--retry-failed", action="store_true", help="Only retry rows cached as failed.")
    parser.add_argument("--force", action="store_true", help="Ignore cache and rescore selected rows.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and write no API results.")
    parser.add_argument("--sleep-sec", type=float, default=0.2)
    parser.add_argument("--timeout-sec", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=20, help="Concurrent API scoring workers.")
    return parser.parse_args()


def build_prompt(row: pd.Series) -> str:
    return f"""You are a financial news analyst labeling news for a reinforcement-learning portfolio experiment.

Task:
Given one target ticker, one trading date, and news summaries available before the trading decision, estimate the likely short-term price impact on the target asset only.

Return only valid JSON with:
{{
  "impact_direction": integer in [-2, -1, 0, 1, 2],
  "impact_size": integer in [0, 1, 2, 3],
  "confidence": float between 0 and 1,
  "ticker_relevance": float between 0 and 1
}}

Field definitions:
- impact_direction measures expected short-term price impact direction on the target ticker, not article tone or general sentiment.
- impact_direction = -2 means strongly negative, -1 weakly negative, 0 neutral or unclear, 1 weakly positive, 2 strongly positive.
- impact_size measures event importance regardless of direction.
- impact_size = 0 means no meaningful event impact, 1 small, 2 medium, 3 large.
- confidence measures how certain you are that the direction and size are supported by the summaries.
- ticker_relevance measures how directly the summaries concern the target ticker instead of only its sector, peers, suppliers, customers, ETFs, commodities, or the broad market.

Decision rules:
- If the news mainly concerns competitors, suppliers, customers, ETFs, commodities, or the broader market, score only the implied impact on the target ticker and reduce ticker_relevance when the link is indirect.
- If evidence is mixed, stale, promotional, vague, or insufficient, use impact_direction = 0 and low confidence.
- Use impact_size = 0 whenever impact_direction = 0.
- Do not infer facts that are not present in the summaries.
- Do not use future information after the given trading date.
- Ignore direct market-reaction language such as stock rose, shares fell, gained, dropped, surged, plunged, or closed higher/lower; label the economic content of the news, not the already-observed price move.
- Do not reward article tone. Positive wording without a concrete valuation, cash-flow, demand, cost, regulatory, legal, financing, or risk mechanism should be neutral.
- Prefer conservative labels: reserve -2 or 2 for clearly material, ticker-specific events.

Event size anchors:
- impact_size = 3: large and direct event likely to materially affect revenue, cost, demand, supply, financing, regulation, litigation, earnings expectations, or commodity exposure.
- impact_size = 2: medium event with a plausible but not decisive near-term impact.
- impact_size = 1: small, indirect, or weakly material event.
- impact_size = 0: neutral, unclear, generic, unrelated, or no plausible short-term mechanism.

Important:
- Do not output news_impact_score. It will be computed deterministically after your JSON as:
  (impact_direction / 2) * (impact_size / 3) * confidence * ticker_relevance.
- Do not output no_news_mask. This row has news; no_news_mask is assigned by the data pipeline for dates without news.

Ticker: {row["tic"]}
Trading date: {row["date"]}
News count: {row["news_count"]}
News summaries:
{row["summaries_for_llm"]}
"""


def input_hash(row: pd.Series, model: str) -> str:
    payload = {
        "date": str(row["date"]),
        "tic": str(row["tic"]),
        "news_count": int(row["news_count"]),
        "summaries_for_llm": str(row["summaries_for_llm"]),
        "prompt_version": PROMPT_VERSION,
        "model": model,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def normalize_score(parsed: dict[str, Any]) -> dict[str, Any]:
    direction = int(parsed.get("impact_direction", parsed.get("movement_direction", parsed.get("direction", 0))))
    strength = int(parsed.get("impact_size", parsed.get("impact_strength", parsed.get("strength", 0))))
    confidence = float(parsed.get("confidence", 0.0))
    relevance = float(parsed.get("ticker_relevance", parsed.get("relevance", 0.0)))

    if direction not in ALLOWED_DIRECTIONS:
        direction = 0
    if strength not in ALLOWED_STRENGTHS:
        strength = 0
    confidence = max(0.0, min(1.0, confidence))
    relevance = max(0.0, min(1.0, relevance))

    llm_sentiment = direction + 3
    news_impact_score = (direction / 2.0) * (strength / 3.0) * confidence * relevance
    return {
        "llm_sentiment": llm_sentiment,
        "impact_direction": direction,
        "impact_size": strength,
        "confidence": confidence,
        "ticker_relevance": relevance,
        "news_impact_score": news_impact_score,
    }


def deepseek_chat(api_key: str, args: argparse.Namespace, prompt: str) -> str:
    endpoint = args.api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Return only valid JSON. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib_request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib_request.urlopen(request, timeout=args.timeout_sec) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    return parsed["choices"][0]["message"]["content"]


def load_cache(cache_path: Path) -> pd.DataFrame:
    if not cache_path.exists():
        return pd.DataFrame()
    return pd.read_csv(cache_path, dtype=str).fillna("")


def append_cache(cache_path: Path, record: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    exists = cache_path.exists()
    with cache_path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(record.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def should_score(row_hash: str, cache: pd.DataFrame, args: argparse.Namespace) -> bool:
    if args.force or cache.empty:
        return True
    hits = cache[cache["input_hash"] == row_hash]
    if hits.empty:
        return not args.retry_failed
    latest = hits.iloc[-1]
    status = latest.get("status", "")
    if args.retry_failed:
        return status != "success"
    if args.resume:
        return status != "success"
    return False


def fallback_score() -> dict[str, Any]:
    return {
        "llm_sentiment": 3,
        "impact_direction": 0,
        "impact_size": 0,
        "confidence": 0.0,
        "ticker_relevance": 0.0,
        "news_impact_score": 0.0,
    }


def cache_to_scores(cache: pd.DataFrame, prompt_version: str, model: str) -> pd.DataFrame:
    success = cache[cache["status"] == "success"].copy()
    if success.empty:
        return pd.DataFrame()
    success = success[(success["prompt_version"] == prompt_version) & (success["model"] == model)].copy()
    if success.empty:
        return pd.DataFrame()
    success = success.drop_duplicates("input_hash", keep="last")
    records = []
    for row in success.itertuples(index=False):
        parsed = json.loads(row.response_json)
        records.append(
            {
                "date": row.date,
                "tic": row.tic,
                "news_count": int(row.news_count),
                **normalize_score(parsed),
                "parse_status": "success",
                "api_status": "success",
                "input_hash": row.input_hash,
                "prompt_version": row.prompt_version,
                "model": row.model,
            }
        )
    return pd.DataFrame(records)


def build_panel_outputs(scores: pd.DataFrame, state_path: Path, output_dir: Path, audit_dir: Path) -> None:
    state = pd.read_csv(state_path)
    panel = state[["date", "tic", "has_news", "signal_missing_mask", "news_count"]].copy()
    panel = panel.rename(columns={"signal_missing_mask": "no_news_mask"})
    panel = panel.merge(scores, on=["date", "tic", "news_count"], how="left")

    scored_mask = panel["llm_sentiment"].notna()
    panel["llm_parse_failed"] = ((panel["has_news"] == 1) & (~scored_mask)).astype(int)
    panel["llm_api_failed"] = panel["llm_parse_failed"]

    defaults = fallback_score()
    for key, value in defaults.items():
        if key not in panel.columns:
            panel[key] = value
        panel[key] = panel[key].fillna(value)
    panel["llm_sentiment"] = panel["llm_sentiment"].astype(int).clip(1, 5)
    panel["impact_direction"] = panel["impact_direction"].astype(int).clip(-2, 2)
    panel["impact_size"] = panel["impact_size"].astype(int).clip(0, 3)
    panel["no_news_mask"] = panel["no_news_mask"].astype(int).clip(0, 1)
    if not scores.empty and "no_news_mask" not in scores.columns:
        scores = scores.copy()
        scores["no_news_mask"] = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output_dir / "llm_scores_news_days.csv", index=False, encoding="utf-8-sig")
    panel.to_csv(output_dir / "llm_scores_panel_18_5.csv", index=False, encoding="utf-8-sig")
    panel[["date", "tic", "llm_sentiment"]].to_csv(
        output_dir / "llm_policy_sentiment_news_covered_18_5.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "panel_rows": int(len(panel)),
        "news_rows": int((panel["has_news"] == 1).sum()),
        "scored_news_rows": int(scored_mask.sum()),
        "parse_or_api_failed_rows": int(panel["llm_parse_failed"].sum()),
        "missing_rows": int((panel["no_news_mask"] == 1).sum()),
    }
    (audit_dir / "llm_scoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    panel.groupby("tic").agg(
        rows=("tic", "size"),
        news_rows=("has_news", "sum"),
        failed_rows=("llm_parse_failed", "sum"),
        avg_sentiment=("llm_sentiment", "mean"),
        avg_confidence=("confidence", "mean"),
        avg_ticker_relevance=("ticker_relevance", "mean"),
        avg_news_impact_score=("news_impact_score", "mean"),
    ).reset_index().to_csv(audit_dir / "llm_coverage_by_ticker.csv", index=False, encoding="utf-8-sig")
    panel.groupby("llm_sentiment").size().rename("count").reset_index().to_csv(
        audit_dir / "llm_score_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )


def score_row(row: pd.Series, api_key: str, args: argparse.Namespace) -> dict[str, Any]:
    prompt = build_prompt(row)
    status = "api_failed"
    raw_response = ""
    response_json = "{}"
    error_type = ""
    error_message = ""
    attempts = 0
    for attempt in range(args.max_retries + 1):
        attempts = attempt + 1
        try:
            raw_response = deepseek_chat(api_key, args, prompt)
            parsed = extract_json(raw_response)
            normalized = normalize_score(parsed)
            response_json = json.dumps(normalized, ensure_ascii=False)
            status = "success"
            error_type = ""
            error_message = ""
            break
        except Exception as error:
            error_type = type(error).__name__
            error_message = str(error)[:500]
            status = "parse_failed" if raw_response else "api_failed"
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
    if args.sleep_sec > 0:
        time.sleep(args.sleep_sec)

    return {
        "request_id": f"{PROMPT_VERSION}:{row['input_hash'][:16]}",
        "date": row["date"],
        "tic": row["tic"],
        "input_hash": row["input_hash"],
        "prompt_version": PROMPT_VERSION,
        "model": args.model,
        "temperature": args.temperature,
        "news_count": int(row["news_count"]),
        "summaries_for_llm": row["summaries_for_llm"],
        "raw_response": raw_response,
        "response_json": response_json,
        "status": status,
        "attempts": attempts,
        "error_type": error_type,
        "error_message": error_message,
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }


def main() -> None:
    args = parse_args()
    if args.resume and args.force:
        raise ValueError("Use only one of --resume and --force.")
    if args.retry_failed and args.force:
        raise ValueError("Use only one of --retry-failed and --force.")

    df = pd.read_csv(args.input)
    required = {"date", "tic", "news_count", "summaries_for_llm"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input missing columns: {sorted(missing)}")
    if args.limit is not None:
        df = df.head(args.limit).copy()
    df["input_hash"] = df.apply(lambda row: input_hash(row, args.model), axis=1)

    cache_path = args.output_dir / "llm_scoring_cache.csv"
    cache = load_cache(cache_path)
    rows_to_score = [row for _, row in df.iterrows() if should_score(row["input_hash"], cache, args)]

    print(f"input rows selected: {len(df)}")
    print(f"rows needing API scoring: {len(rows_to_score)}")
    print(f"model: {args.model}")
    print(f"workers: {args.workers}")
    print(f"cache: {cache_path}")
    if args.dry_run:
        if len(df) > 0:
            print("\nPrompt preview:\n")
            print(build_prompt(df.iloc[0])[:1800])
        return

    if rows_to_score:
        api_key = os.getenv(args.api_key_env, "").strip()
        if not api_key:
            raise EnvironmentError(f"Missing API key env var: {args.api_key_env}")
        max_workers = max(1, int(args.workers))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(score_row, row, api_key, args) for row in rows_to_score]
            completed = as_completed(futures)
            progress = (
                tqdm(completed, total=len(futures), desc="DeepSeek scoring", unit="row")
                if tqdm is not None
                else completed
            )
            for idx, future in enumerate(progress, start=1):
                record = future.result()
                append_cache(cache_path, record)
                if tqdm is None and (idx % 25 == 0 or idx == len(futures)):
                    print(f"scored {idx}/{len(futures)}")

    final_cache = load_cache(cache_path)
    scores = cache_to_scores(final_cache, PROMPT_VERSION, args.model)
    build_panel_outputs(scores, args.state_panel, args.output_dir, args.audit_dir)
    print("Scoring outputs generated.")
    print(f"full scores: {args.output_dir / 'llm_scores_news_days.csv'}")
    print(f"panel: {args.output_dir / 'llm_scores_panel_18_5.csv'}")
    print(f"FinXplore sentiment: {args.output_dir / 'llm_policy_sentiment_news_covered_18_5.csv'}")


if __name__ == "__main__":
    main()
