"""Phase 3.1 no-news / MNAR diagnostics for FinXplore experiments.

This script is read-only with respect to experiment result directories. It
checks whether no-news observations are encoded distinctly from neutral-news
observations, then reports capped action-channel performance by coverage group.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "experiment_logs"
LLM_PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "news_covered_18_5" / "llm_scores_panel_18_5.csv"
TRADING_DAYS = 252
EXTENDED_ASSETS = {"QQQ", "XLF", "XLE", "USO", "GLD"}


@dataclass(frozen=True)
class RunSpec:
    code: str
    label: str
    role: str


RUN_SPECS = [
    RunSpec("33", "no-llm-action-cap", "cap_baseline"),
    RunSpec("34", "score-only-action-cap", "llm_score"),
    RunSpec("34a", "score-cap-shuffle-date", "negative_control"),
    RunSpec("34b", "score-cap-shuffle-ticker", "negative_control"),
    RunSpec("34c", "score-cap-random-score", "negative_control"),
    RunSpec("35", "coverage-gated-action-cap", "coverage_encoder"),
    RunSpec("36", "mlp-action-cap", "parameter_matched_mlp"),
]


def _find_run_dir(code: str) -> Path:
    candidates = [path for path in RESULTS_DIR.iterdir() if path.is_dir() and path.name.startswith(f"{code}_")]
    if not candidates:
        raise FileNotFoundError(f"No result directory found for run {code}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_step_csv(run_dir: Path) -> pd.DataFrame:
    frames: list[tuple[int, int, int, Path, pd.DataFrame]] = []
    for csv_path in run_dir.glob("*.csv"):
        frame = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "date" not in frame.columns or "portfolio_return" not in frame.columns:
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        min_year = frame["date"].dropna().min().year if not frame["date"].dropna().empty else 0
        name_score = int("测试" in csv_path.name or "test" in csv_path.name.lower())
        period_score = int(min_year >= 2022)
        frames.append((name_score, period_score, -len(frame), csv_path, frame))
    if not frames:
        raise FileNotFoundError(f"No valid step CSV found under {run_dir}")
    frames.sort(reverse=True)
    return frames[0][4].sort_values("date").reset_index(drop=True)


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _load_llm_panel() -> pd.DataFrame:
    panel = pd.read_csv(LLM_PANEL_PATH, encoding="utf-8-sig")
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    for col in [
        "has_news",
        "no_news_mask",
        "news_count",
        "confidence",
        "ticker_relevance",
        "news_impact_score",
    ]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(0.0)
    panel["evidence_quality_calc"] = (
        panel["confidence"] * panel["ticker_relevance"] * (1.0 - panel["no_news_mask"])
    )
    panel["is_extended"] = panel["tic"].isin(EXTENDED_ASSETS)
    panel["is_neutral_news"] = (panel["no_news_mask"] == 0) & (panel["news_impact_score"].abs() < 1e-12)
    return panel


def _panel_semantics(panel: pd.DataFrame) -> pd.DataFrame:
    groups = {
        "all_ticker_days": pd.Series(True, index=panel.index),
        "no_news_ticker_days": panel["no_news_mask"] == 1,
        "has_news_ticker_days": panel["no_news_mask"] == 0,
        "neutral_news_ticker_days": panel["is_neutral_news"],
    }
    rows: list[dict[str, Any]] = []
    for group, mask in groups.items():
        subset = panel.loc[mask]
        rows.append(
            {
                "group": group,
                "rows": int(len(subset)),
                "date_count": int(subset["date"].nunique()),
                "ticker_count": int(subset["tic"].nunique()),
                "no_news_share": float((subset["no_news_mask"] == 1).mean()) if len(subset) else 0.0,
                "has_news_share": float((subset["has_news"] == 1).mean()) if len(subset) else 0.0,
                "avg_news_count": float(subset["news_count"].mean()) if len(subset) else 0.0,
                "avg_news_impact_score": float(subset["news_impact_score"].mean()) if len(subset) else 0.0,
                "avg_confidence": float(subset["confidence"].mean()) if len(subset) else 0.0,
                "avg_ticker_relevance": float(subset["ticker_relevance"].mean()) if len(subset) else 0.0,
                "avg_evidence_quality": float(subset["evidence_quality_calc"].mean()) if len(subset) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _semantic_violations(panel: pd.DataFrame) -> pd.DataFrame:
    checks = [
        {
            "check": "no_news_mask_1_requires_has_news_0",
            "violations": int(((panel["no_news_mask"] == 1) & (panel["has_news"] != 0)).sum()),
        },
        {
            "check": "no_news_mask_1_requires_news_count_0",
            "violations": int(((panel["no_news_mask"] == 1) & (panel["news_count"] != 0)).sum()),
        },
        {
            "check": "has_news_1_requires_no_news_mask_0",
            "violations": int(((panel["has_news"] == 1) & (panel["no_news_mask"] != 0)).sum()),
        },
        {
            "check": "neutral_news_is_not_no_news",
            "violations": int((panel["is_neutral_news"] & (panel["no_news_mask"] == 1)).sum()),
        },
    ]
    return pd.DataFrame(checks)


def _coverage_by_date(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for date, subset in panel.groupby("date", sort=True):
        ext = subset[subset["is_extended"]]
        ext_density = float((ext["no_news_mask"] == 0).mean()) if len(ext) else 0.0
        all_density = float((subset["no_news_mask"] == 0).mean()) if len(subset) else 0.0
        rows.append(
            {
                "decision_date": date,
                "all_news_density": all_density,
                "extended_news_density": ext_density,
                "all_no_news_extended_day": bool((ext["no_news_mask"] == 1).all()) if len(ext) else False,
                "news_ticker_days_extended": int((ext["no_news_mask"] == 0).sum()),
                "no_news_ticker_days_extended": int((ext["no_news_mask"] == 1).sum()),
            }
        )
    coverage = pd.DataFrame(rows)
    q25 = coverage["extended_news_density"].quantile(0.25)
    q75 = coverage["extended_news_density"].quantile(0.75)

    def label(row: pd.Series) -> str:
        if bool(row["all_no_news_extended_day"]):
            return "all_no_news_extended_day"
        if row["extended_news_density"] <= q25:
            return "news_sparse_day"
        if row["extended_news_density"] >= q75:
            return "news_dense_day"
        return "news_mid_day"

    coverage["day_coverage_group"] = coverage.apply(label, axis=1)
    coverage["extended_density_q25"] = float(q25)
    coverage["extended_density_q75"] = float(q75)
    return coverage


def _portfolio_weight_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]


def _add_turnover(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    weight_cols = _portfolio_weight_columns(enriched)
    if not weight_cols:
        enriched["turnover_estimate"] = 0.0
        return enriched
    weights = enriched[weight_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    turnover = weights.diff().abs().sum(axis=1) / 2.0
    enriched["turnover_estimate"] = turnover.fillna(0.0)
    return enriched


def _wealth_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min()) if len(drawdown) else 0.0


def _metrics(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "n_steps": 0,
            "annual_return": 0.0,
            "annual_volatility": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "turnover": 0.0,
            "accept_rate": 0.0,
            "selected_no_news_rate": 0.0,
            "avg_evidence_quality": 0.0,
        }
    returns = pd.to_numeric(frame["portfolio_return"], errors="coerce").fillna(0.0)
    std = float(returns.std(ddof=1))
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    no_news = pd.to_numeric(frame.get("selected_no_news_mask_joined", frame.get("selected_no_news_mask", 0.0)), errors="coerce").fillna(0.0)
    evidence = pd.to_numeric(frame.get("selected_evidence_quality_joined", frame.get("evidence_quality", 0.0)), errors="coerce").fillna(0.0)
    return {
        "n_steps": int(len(frame)),
        "annual_return": float(returns.mean() * TRADING_DAYS),
        "annual_volatility": float(std * np.sqrt(TRADING_DAYS)),
        "sharpe": float((returns.mean() / std) * np.sqrt(TRADING_DAYS)) if std else 0.0,
        "max_drawdown": _wealth_drawdown(returns),
        "turnover": float(pd.to_numeric(frame["turnover_estimate"], errors="coerce").fillna(0.0).mean()),
        "accept_rate": float(accept.mean()),
        "selected_no_news_rate": float((no_news == 1).mean()),
        "avg_evidence_quality": float(evidence.mean()),
    }


def _selected_event_group(row: pd.Series) -> str:
    no_news = float(row.get("selected_no_news_mask_joined", row.get("selected_no_news_mask", 0.0)))
    score = float(row.get("selected_news_impact_score", 0.0))
    confidence = float(row.get("selected_confidence_joined", row.get("selected_confidence", 0.0)))
    relevance = float(row.get("selected_ticker_relevance_joined", row.get("selected_ticker_relevance", 0.0)))
    if no_news == 1:
        return "selected_no_news"
    if abs(score) < 1e-12:
        return "selected_neutral_news"
    if confidence < 0.5:
        return "selected_low_confidence_news"
    if relevance < 0.5:
        return "selected_low_relevance_news"
    return "selected_valid_nonzero_news"


def _enrich_run_frame(frame: pd.DataFrame, panel: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    enriched = _add_turnover(frame)
    enriched["decision_date"] = pd.to_datetime(enriched.get("decision_date", enriched["date"]), errors="coerce")
    enriched["selected_asset"] = enriched["selected_asset"].astype(str)
    selected_panel = panel[
        [
            "date",
            "tic",
            "no_news_mask",
            "has_news",
            "news_count",
            "news_impact_score",
            "confidence",
            "ticker_relevance",
            "evidence_quality_calc",
            "is_neutral_news",
        ]
    ].rename(
        columns={
            "date": "decision_date",
            "tic": "selected_asset",
            "no_news_mask": "selected_no_news_mask_joined",
            "has_news": "selected_has_news",
            "news_count": "selected_news_count",
            "news_impact_score": "selected_news_impact_score",
            "confidence": "selected_confidence_joined",
            "ticker_relevance": "selected_ticker_relevance_joined",
            "evidence_quality_calc": "selected_evidence_quality_joined",
            "is_neutral_news": "selected_is_neutral_news",
        }
    )
    enriched = enriched.merge(selected_panel, on=["decision_date", "selected_asset"], how="left")
    enriched = enriched.merge(coverage, on="decision_date", how="left")
    enriched["selected_event_group"] = enriched.apply(_selected_event_group, axis=1)
    return enriched


def _group_metrics(runs: list[dict[str, Any]], group_col: str, dimension: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        frame = run["frame"]
        for group, subset in frame.groupby(group_col, dropna=False):
            row = {
                "run_code": run["code"],
                "run": run["label"],
                "role": run["role"],
                "dimension": dimension,
                "group": str(group),
            }
            row.update(_metrics(subset))
            rows.append(row)
    return pd.DataFrame(rows)


def _run_selected_summary(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        frame = run["frame"]
        row = {
            "run_code": run["code"],
            "run": run["label"],
            "role": run["role"],
            "rows": int(len(frame)),
            "selected_no_news_share": float((frame["selected_event_group"] == "selected_no_news").mean()),
            "selected_neutral_news_share": float((frame["selected_event_group"] == "selected_neutral_news").mean()),
            "selected_valid_nonzero_news_share": float((frame["selected_event_group"] == "selected_valid_nonzero_news").mean()),
            "selected_low_quality_news_share": float(
                frame["selected_event_group"].isin(
                    ["selected_low_confidence_news", "selected_low_relevance_news"]
                ).mean()
            ),
            "avg_selected_confidence": float(frame["selected_confidence_joined"].fillna(0.0).mean()),
            "avg_selected_ticker_relevance": float(frame["selected_ticker_relevance_joined"].fillna(0.0).mean()),
            "avg_selected_evidence_quality": float(frame["selected_evidence_quality_joined"].fillna(0.0).mean()),
            "join_missing_rows": int(frame["selected_no_news_mask_joined"].isna().sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt_pct(value: float) -> str:
    return "" if pd.isna(value) else f"{value * 100:.2f}%"


def _fmt_num(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.4f}"


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    rows = [columns, ["---"] * len(columns)]
    for _, row in frame[columns].iterrows():
        rows.append([str(row[col]) for col in columns])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _display(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    percent_cols = [
        "no_news_share",
        "has_news_share",
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "turnover",
        "accept_rate",
        "selected_no_news_rate",
        "avg_evidence_quality",
        "selected_no_news_share",
        "selected_neutral_news_share",
        "selected_valid_nonzero_news_share",
        "selected_low_quality_news_share",
        "avg_selected_confidence",
        "avg_selected_ticker_relevance",
        "avg_selected_evidence_quality",
    ]
    for col in percent_cols:
        if col in display:
            display[col] = display[col].map(_fmt_pct)
    for col in ["sharpe", "avg_news_count", "avg_news_impact_score", "avg_confidence", "avg_ticker_relevance"]:
        if col in display:
            display[col] = display[col].map(_fmt_num)
    return display


def _write_audit(
    panel_summary: pd.DataFrame,
    violations: pd.DataFrame,
    selected_summary: pd.DataFrame,
    selected_group_metrics: pd.DataFrame,
    day_group_metrics: pd.DataFrame,
) -> None:
    violation_count = int(violations["violations"].sum())
    no_news_row = panel_summary.loc[panel_summary["group"] == "no_news_ticker_days"].iloc[0]
    neutral_row = panel_summary.loc[panel_summary["group"] == "neutral_news_ticker_days"].iloc[0]

    selected_display = _display(selected_summary)
    selected_group_display = _display(selected_group_metrics)
    day_group_display = _display(day_group_metrics)
    panel_display = _display(panel_summary)

    focus_selected = selected_group_display[
        selected_group_display["group"].isin(["selected_no_news", "selected_neutral_news", "selected_valid_nonzero_news"])
    ].copy()
    focus_days = day_group_display[
        day_group_display["group"].isin(["all_no_news_extended_day", "news_sparse_day", "news_dense_day"])
    ].copy()

    conclusion = (
        "no_news_mask 的数据语义检查通过；但当前 Phase 3 capped 结果仍不能证明模型稳定利用了 informative missingness。"
        if violation_count == 0
        else "no_news_mask 存在语义违规，必须先修数据契约再解释 MNAR。"
    )

    lines = [
        "# Phase 3.1 No-news / MNAR Diagnostic Audit",
        "",
        "## 目的",
        "",
        "本审计检查 `no_news_mask=1` 是否真表示 `date + tic` 无可用新闻，并比较 no-news、neutral-news 和 news-dense / news-sparse 条件下的 capped action-channel 表现。",
        "",
        "## 结论",
        "",
        conclusion,
        "",
        f"- 语义违规总数：`{violation_count}`。",
        f"- no-news ticker-days：`{int(no_news_row['rows'])}`，平均 evidence quality `{_fmt_pct(float(no_news_row['avg_evidence_quality']))}`。",
        f"- neutral-news ticker-days：`{int(neutral_row['rows'])}`，平均 confidence `{_fmt_pct(float(neutral_row['avg_confidence']))}`，平均 relevance `{_fmt_pct(float(neutral_row['avg_ticker_relevance']))}`。",
        "- 解释边界：no-news 与 neutral-news 在输入上可区分，但 Phase 3.0-B 的负控已失败，所以不能把收益提升归因给真实 LLM evidence。",
        "",
        "## 数据语义检查",
        "",
        _markdown_table(violations, ["check", "violations"]),
        "",
        "## Panel 输入差异",
        "",
        _markdown_table(
            panel_display,
            [
                "group",
                "rows",
                "date_count",
                "ticker_count",
                "no_news_share",
                "has_news_share",
                "avg_news_count",
                "avg_news_impact_score",
                "avg_confidence",
                "avg_ticker_relevance",
                "avg_evidence_quality",
            ],
        ),
        "",
        "## 各实验选中候选资产的 coverage 构成",
        "",
        _markdown_table(
            selected_display,
            [
                "run_code",
                "run",
                "selected_no_news_share",
                "selected_neutral_news_share",
                "selected_valid_nonzero_news_share",
                "selected_low_quality_news_share",
                "avg_selected_confidence",
                "avg_selected_ticker_relevance",
                "avg_selected_evidence_quality",
                "join_missing_rows",
            ],
        ),
        "",
        "## Selected Event Group 指标",
        "",
        _markdown_table(
            focus_selected,
            [
                "run_code",
                "run",
                "group",
                "n_steps",
                "annual_return",
                "annual_volatility",
                "sharpe",
                "max_drawdown",
                "turnover",
                "accept_rate",
                "selected_no_news_rate",
                "avg_evidence_quality",
            ],
        ),
        "",
        "## News Density Day Group 指标",
        "",
        _markdown_table(
            focus_days,
            [
                "run_code",
                "run",
                "group",
                "n_steps",
                "annual_return",
                "annual_volatility",
                "sharpe",
                "max_drawdown",
                "turnover",
                "accept_rate",
                "selected_no_news_rate",
                "avg_evidence_quality",
            ],
        ),
        "",
        "## 生成文件",
        "",
        "- `docs\\experiment_logs\\phase3_1_no_news_panel_semantics.csv`",
        "- `docs\\experiment_logs\\phase3_1_no_news_selected_summary.csv`",
        "- `docs\\experiment_logs\\phase3_1_no_news_group_metrics.csv`",
        "- `docs\\experiment_logs\\phase3_1_no_news_mnar_audit.md`",
        "",
    ]
    (OUTPUT_DIR / "phase3_1_no_news_mnar_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = _load_llm_panel()
    coverage = _coverage_by_date(panel)
    panel_summary = _panel_semantics(panel)
    violations = _semantic_violations(panel)

    runs: list[dict[str, Any]] = []
    for spec in RUN_SPECS:
        run_dir = _find_run_dir(spec.code)
        frame = _read_step_csv(run_dir)
        enriched = _enrich_run_frame(frame, panel, coverage)
        runs.append({"code": spec.code, "label": spec.label, "role": spec.role, "frame": enriched})

    selected_summary = _run_selected_summary(runs)
    selected_group_metrics = _group_metrics(runs, "selected_event_group", "selected_event_group")
    day_group_metrics = _group_metrics(runs, "day_coverage_group", "day_coverage_group")
    group_metrics = pd.concat([selected_group_metrics, day_group_metrics], ignore_index=True)

    panel_summary.to_csv(OUTPUT_DIR / "phase3_1_no_news_panel_semantics.csv", index=False, encoding="utf-8-sig")
    violations.to_csv(OUTPUT_DIR / "phase3_1_no_news_semantic_violations.csv", index=False, encoding="utf-8-sig")
    selected_summary.to_csv(OUTPUT_DIR / "phase3_1_no_news_selected_summary.csv", index=False, encoding="utf-8-sig")
    group_metrics.to_csv(OUTPUT_DIR / "phase3_1_no_news_group_metrics.csv", index=False, encoding="utf-8-sig")
    _write_audit(panel_summary, violations, selected_summary, selected_group_metrics, day_group_metrics)

    print("Wrote Phase 3.1 no-news / MNAR diagnostics:")
    print(OUTPUT_DIR / "phase3_1_no_news_panel_semantics.csv")
    print(OUTPUT_DIR / "phase3_1_no_news_semantic_violations.csv")
    print(OUTPUT_DIR / "phase3_1_no_news_selected_summary.csv")
    print(OUTPUT_DIR / "phase3_1_no_news_group_metrics.csv")
    print(OUTPUT_DIR / "phase3_1_no_news_mnar_audit.md")


if __name__ == "__main__":
    main()
