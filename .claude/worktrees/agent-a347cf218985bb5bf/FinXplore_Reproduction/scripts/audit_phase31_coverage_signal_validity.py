"""Offline coverage-pattern signal validity audit for Phase 3.1.

The audit treats LLM news fields as decision-date evidence and evaluates their
association with forward realized returns and volatility. It does not train or
modify any model.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finxplore.data import add_coverage_event_features


DATA_DIR = PROJECT_ROOT / "data" / "processed" / "news_covered_18_5"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "experiment_logs"
LLM_PANEL_PATH = DATA_DIR / "llm_scores_panel_18_5.csv"
MARKET_PANEL_PATH = DATA_DIR / "market_panel_18_5.csv"
OUTPUT_CSV = OUTPUT_DIR / "phase3_1_coverage_signal_validity.csv"
OUTPUT_MD = OUTPUT_DIR / "phase3_1_coverage_signal_validity.md"
EXTENDED_ASSETS = {"QQQ", "XLF", "XLE", "USO", "GLD"}


def _forward_targets(market: pd.DataFrame) -> pd.DataFrame:
    market = market.copy()
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    market["pct_change"] = pd.to_numeric(market["pct_change"], errors="coerce").fillna(0.0)
    rows: list[pd.DataFrame] = []
    for _, group in market.sort_values(["tic", "date"]).groupby("tic", sort=False):
        frame = group[["date", "tic", "pct_change"]].copy().reset_index(drop=True)
        returns = frame["pct_change"].to_numpy(dtype=float)
        next_day = np.full(len(frame), np.nan, dtype=float)
        ret_5d = np.full(len(frame), np.nan, dtype=float)
        vol_next = np.full(len(frame), np.nan, dtype=float)
        vol_5d = np.full(len(frame), np.nan, dtype=float)
        for idx in range(len(frame)):
            window = returns[idx + 1 : idx + 6]
            if len(window) >= 1:
                next_day[idx] = window[0]
                vol_next[idx] = abs(window[0])
                ret_5d[idx] = float(np.prod(1.0 + window) - 1.0)
                vol_5d[idx] = float(np.std(window, ddof=1)) if len(window) >= 2 else 0.0
        frame["next_day_return"] = next_day
        frame["return_5d"] = ret_5d
        frame["next_day_volatility"] = vol_next
        frame["volatility_5d"] = vol_5d
        rows.append(frame.drop(columns=["pct_change"]))
    return pd.concat(rows, ignore_index=True)


def _load_panel_with_targets() -> pd.DataFrame:
    llm = pd.read_csv(LLM_PANEL_PATH, encoding="utf-8-sig")
    llm["date"] = pd.to_datetime(llm["date"], errors="coerce")
    llm = add_coverage_event_features(llm)
    llm["coverage_quality"] = llm["evidence_quality"]
    llm["effective_score"] = llm["effective_news_impact"]
    llm["is_extended"] = llm["tic"].isin(EXTENDED_ASSETS)
    llm["is_neutral_news"] = (llm["no_news_mask"] == 0) & (pd.to_numeric(llm["news_impact_score"], errors="coerce").fillna(0.0).abs() < 1e-12)
    market = pd.read_csv(MARKET_PANEL_PATH, encoding="utf-8-sig")
    targets = _forward_targets(market)
    merged = llm.merge(targets, on=["date", "tic"], how="left")
    return merged


def _safe_corr(frame: pd.DataFrame, left: str, right: str) -> float:
    values = frame[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(values) < 3:
        return np.nan
    if values[left].std(ddof=1) <= 1e-12 or values[right].std(ddof=1) <= 1e-12:
        return np.nan
    return float(values[left].corr(values[right]))


def _group_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    no_news = pd.to_numeric(frame["no_news_mask"], errors="coerce").fillna(1.0)
    confidence = pd.to_numeric(frame["confidence"], errors="coerce").fillna(0.0)
    relevance = pd.to_numeric(frame["ticker_relevance"], errors="coerce").fillna(0.0)
    return {
        "all_ticker_days": pd.Series(True, index=frame.index),
        "has_news": no_news == 0,
        "no_news": no_news == 1,
        "neutral_news_score0_has_news": frame["is_neutral_news"],
        "score0_no_news": (pd.to_numeric(frame["news_impact_score"], errors="coerce").fillna(0.0).abs() < 1e-12) & (no_news == 1),
        "high_conf_high_rel_news": (no_news == 0) & (confidence >= 0.6) & (relevance >= 0.7),
        "low_conf_or_low_rel_news": (no_news == 0) & ((confidence < 0.6) | (relevance < 0.7)),
        "extended_assets": frame["is_extended"],
    }


def _group_summary_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    targets = ["next_day_return", "return_5d", "next_day_volatility", "volatility_5d"]
    rows: list[dict[str, Any]] = []
    for group_name, mask in _group_masks(frame).items():
        subset = frame.loc[mask].copy()
        row: dict[str, Any] = {
            "section": "group_summary",
            "group": group_name,
            "signal": "",
            "target": "",
            "n": int(len(subset)),
            "value": np.nan,
            "mean_news_impact_score": float(pd.to_numeric(subset["news_impact_score"], errors="coerce").fillna(0.0).mean()) if len(subset) else np.nan,
            "mean_effective_score": float(pd.to_numeric(subset["effective_score"], errors="coerce").fillna(0.0).mean()) if len(subset) else np.nan,
            "mean_coverage_quality": float(pd.to_numeric(subset["coverage_quality"], errors="coerce").fillna(0.0).mean()) if len(subset) else np.nan,
            "mean_days_since_last_news": float(pd.to_numeric(subset["days_since_last_news"], errors="coerce").fillna(0.0).mean()) if len(subset) else np.nan,
            "no_news_share": float((pd.to_numeric(subset["no_news_mask"], errors="coerce").fillna(1.0) == 1).mean()) if len(subset) else np.nan,
        }
        for target in targets:
            row[f"mean_{target}"] = float(pd.to_numeric(subset[target], errors="coerce").mean()) if len(subset) else np.nan
            row[f"std_{target}"] = float(pd.to_numeric(subset[target], errors="coerce").std(ddof=1)) if len(subset) else np.nan
        rows.append(row)
    return rows


def _correlation_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    signals = ["news_impact_score", "effective_score", "coverage_quality", "days_since_last_news"]
    targets = ["next_day_return", "return_5d", "next_day_volatility", "volatility_5d"]
    groups = {
        "all_ticker_days": pd.Series(True, index=frame.index),
        "has_news": pd.to_numeric(frame["no_news_mask"], errors="coerce").fillna(1.0) == 0,
        "extended_assets": frame["is_extended"],
    }
    rows: list[dict[str, Any]] = []
    for group_name, mask in groups.items():
        subset = frame.loc[mask].copy()
        for signal in signals:
            for target in targets:
                values = subset[[signal, target]].apply(pd.to_numeric, errors="coerce").dropna()
                rows.append(
                    {
                        "section": "signal_correlation",
                        "group": group_name,
                        "signal": signal,
                        "target": target,
                        "n": int(len(values)),
                        "value": _safe_corr(subset, signal, target),
                        "mean_news_impact_score": np.nan,
                        "mean_effective_score": np.nan,
                        "mean_coverage_quality": np.nan,
                        "mean_days_since_last_news": np.nan,
                        "no_news_share": np.nan,
                        "mean_next_day_return": np.nan,
                        "std_next_day_return": np.nan,
                        "mean_return_5d": np.nan,
                        "std_return_5d": np.nan,
                        "mean_next_day_volatility": np.nan,
                        "std_next_day_volatility": np.nan,
                        "mean_volatility_5d": np.nan,
                        "std_volatility_5d": np.nan,
                    }
                )
    return rows


def _fmt_pct(value: float) -> str:
    return "" if pd.isna(value) else f"{value * 100:.3f}%"


def _fmt_num(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.4f}"


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    rows = [columns, ["---"] * len(columns)]
    for _, row in frame[columns].iterrows():
        rows.append([str(row[col]) for col in columns])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _write_report(summary: pd.DataFrame, correlations: pd.DataFrame) -> None:
    group_display = summary.copy()
    for col in [
        "mean_news_impact_score",
        "mean_effective_score",
        "mean_coverage_quality",
        "no_news_share",
        "mean_next_day_return",
        "mean_return_5d",
        "mean_next_day_volatility",
        "mean_volatility_5d",
    ]:
        group_display[col] = group_display[col].map(_fmt_pct)
    group_display["mean_days_since_last_news"] = group_display["mean_days_since_last_news"].map(_fmt_num)

    corr_focus = correlations.sort_values("value", key=lambda s: s.abs(), ascending=False).head(16).copy()
    corr_focus["value"] = corr_focus["value"].map(_fmt_num)

    no_news = summary.loc[summary["group"] == "no_news"].iloc[0]
    has_news = summary.loc[summary["group"] == "has_news"].iloc[0]
    high = summary.loc[summary["group"] == "high_conf_high_rel_news"].iloc[0]
    low = summary.loc[summary["group"] == "low_conf_or_low_rel_news"].iloc[0]

    lines = [
        "# Phase 3.1 Coverage Signal Validity Audit",
        "",
        "## 目的",
        "",
        "本审计只做离线统计：把 LLM coverage pattern 视为决策日可见证据，检查其与未来收益和波动目标的关系，不训练模型。",
        "",
        "## 结论",
        "",
        f"- has-news ticker-days: `{int(has_news['n'])}`，no-news ticker-days: `{int(no_news['n'])}`。",
        f"- no-news 平均 `coverage_quality` 为 `{_fmt_pct(float(no_news['mean_coverage_quality']))}`，has-news 平均为 `{_fmt_pct(float(has_news['mean_coverage_quality']))}`。",
        f"- high-confidence/high-relevance 新闻的 5 日平均收益为 `{_fmt_pct(float(high['mean_return_5d']))}`；low-quality 新闻为 `{_fmt_pct(float(low['mean_return_5d']))}`。",
        "- 如果相关性绝对值很小，这说明 coverage pattern 更适合作为 reliability gate，而不是直接当作强收益预测器。",
        "",
        "## 分组均值",
        "",
        _markdown_table(
            group_display,
            [
                "group",
                "n",
                "no_news_share",
                "mean_news_impact_score",
                "mean_effective_score",
                "mean_coverage_quality",
                "mean_days_since_last_news",
                "mean_next_day_return",
                "mean_return_5d",
                "mean_next_day_volatility",
                "mean_volatility_5d",
            ],
        ),
        "",
        "## 最大相关性绝对值 Top 16",
        "",
        _markdown_table(corr_focus, ["group", "signal", "target", "n", "value"]),
        "",
        "## 输出",
        "",
        f"- `{OUTPUT_CSV.relative_to(PROJECT_ROOT)}`",
        f"- `{OUTPUT_MD.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def _write_report_clean(summary: pd.DataFrame, correlations: pd.DataFrame) -> None:
    group_display = summary.copy()
    for col in [
        "mean_news_impact_score",
        "mean_effective_score",
        "mean_coverage_quality",
        "no_news_share",
        "mean_next_day_return",
        "mean_return_5d",
        "mean_next_day_volatility",
        "mean_volatility_5d",
    ]:
        group_display[col] = group_display[col].map(_fmt_pct)
    group_display["mean_days_since_last_news"] = group_display["mean_days_since_last_news"].map(_fmt_num)

    corr_focus = correlations.sort_values("value", key=lambda s: s.abs(), ascending=False).head(16).copy()
    corr_focus["value"] = corr_focus["value"].map(_fmt_num)

    no_news = summary.loc[summary["group"] == "no_news"].iloc[0]
    has_news = summary.loc[summary["group"] == "has_news"].iloc[0]
    high = summary.loc[summary["group"] == "high_conf_high_rel_news"].iloc[0]
    low = summary.loc[summary["group"] == "low_conf_or_low_rel_news"].iloc[0]

    lines = [
        "# Phase 3.1 Coverage Signal Validity Audit",
        "",
        "## 目的",
        "",
        "本审计只做离线统计：把 LLM coverage pattern 视为决策日可见证据，检查其与未来收益和波动目标的关系，不训练模型。",
        "",
        "## 结论",
        "",
        f"- has-news ticker-days: `{int(has_news['n'])}`，no-news ticker-days: `{int(no_news['n'])}`。",
        f"- no-news 平均 `coverage_quality` 为 `{_fmt_pct(float(no_news['mean_coverage_quality']))}`，has-news 平均为 `{_fmt_pct(float(has_news['mean_coverage_quality']))}`。",
        f"- high-confidence/high-relevance 新闻的 5 日平均收益为 `{_fmt_pct(float(high['mean_return_5d']))}`，low-quality 新闻为 `{_fmt_pct(float(low['mean_return_5d']))}`。",
        "- 如果相关性绝对值很小，这说明 coverage pattern 更适合作为 reliability gate，而不是直接当作强收益预测器。",
        "",
        "## 分组均值",
        "",
        _markdown_table(
            group_display,
            [
                "group",
                "n",
                "no_news_share",
                "mean_news_impact_score",
                "mean_effective_score",
                "mean_coverage_quality",
                "mean_days_since_last_news",
                "mean_next_day_return",
                "mean_return_5d",
                "mean_next_day_volatility",
                "mean_volatility_5d",
            ],
        ),
        "",
        "## 最大相关性绝对值 Top 16",
        "",
        _markdown_table(corr_focus, ["group", "signal", "target", "n", "value"]),
        "",
        "## 输出",
        "",
        f"- `{OUTPUT_CSV.relative_to(PROJECT_ROOT)}`",
        f"- `{OUTPUT_MD.relative_to(PROJECT_ROOT)}`",
        "",
    ]
    OUTPUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = _load_panel_with_targets()
    summary_rows = _group_summary_rows(frame)
    corr_rows = _correlation_rows(frame)
    output = pd.DataFrame(summary_rows + corr_rows)
    output.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    _write_report_clean(
        output[output["section"] == "group_summary"].copy(),
        output[output["section"] == "signal_correlation"].copy(),
    )
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_MD}")


if __name__ == "__main__":
    main()
