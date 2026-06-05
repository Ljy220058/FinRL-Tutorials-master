"""Phase 5/6 dual-view event-state audit.

Compares the capped action-channel baseline and controls with the new dual-view
Coverage-FiLM route. This keeps capped and uncapped protocols separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from scripts.audit_phase30_action_channel import (
    EXTENDED_ASSETS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    _add_benchmark_rows,
    _annualized_metrics,
    _asset_from_weight_col,
    _benchmark_returns,
    _cap_summary,
    _classify,
    _concentration_summary,
    _contribution_frame,
    _display_summary,
    _find_run_dir,
    _fmt_pct,
    _load_market_returns,
    _markdown_table,
    _portfolio_weight_columns,
    _read_step_csv,
    _selection_summary,
)


@dataclass(frozen=True)
class RunSpec:
    code: str
    label: str
    role: str


RUN_SPECS = [
    RunSpec("33", "no-llm-action-cap", "cap_baseline"),
    RunSpec("34", "score-only-action-cap", "score_only"),
    RunSpec("35", "coverage-gated-action-cap", "coverage_gated"),
    RunSpec("36", "mlp-action-cap", "parameter_matched_mlp"),
    RunSpec("37", "dual-view-coverage-film", "dual_view_main"),
    RunSpec("38", "dual-view-shuffle-date", "dual_view_negative_control"),
    RunSpec("39", "dual-view-shuffle-ticker", "dual_view_negative_control"),
    RunSpec("40", "dual-view-random-score", "dual_view_negative_control"),
]


def _summarize_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    market_returns = _load_market_returns()
    summary_rows: list[dict[str, Any]] = []
    contribution_rows: list[pd.DataFrame] = []
    base_dates: pd.Series | None = None

    for spec in RUN_SPECS:
        run_dir = _find_run_dir(spec.code)
        frame = _read_step_csv(run_dir)
        if base_dates is None:
            base_dates = frame["date"]
        contribution = _contribution_frame(frame, market_returns)
        contribution["run_code"] = spec.code
        contribution["run"] = spec.label
        contribution["role"] = spec.role
        contribution_rows.append(contribution)

        existing_contribution = float(contribution.loc[contribution["asset_group"] == "existing", "sum_contribution"].sum())
        extended_contribution = float(contribution.loc[contribution["asset_group"] == "extended", "sum_contribution"].sum())
        weight_cols = _portfolio_weight_columns(frame)
        ext_cols = [col for col in weight_cols if _asset_from_weight_col(col) in EXTENDED_ASSETS]
        avg_extended_weight = (
            float(frame[ext_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).mean())
            if ext_cols
            else 0.0
        )
        cost_returns = _benchmark_returns(frame["date"], market_returns, "COST")
        qqq_returns = _benchmark_returns(frame["date"], market_returns, "QQQ")
        metrics = _annualized_metrics(frame["portfolio_return"])
        row = {
            "run_code": spec.code,
            "run": spec.label,
            "role": spec.role,
            "result_dir": run_dir.name,
            **metrics,
            **_selection_summary(frame),
            **_concentration_summary(frame, contribution),
            **_cap_summary(frame),
            "avg_extended_weight": avg_extended_weight,
            "existing_contribution": existing_contribution,
            "extended_contribution": extended_contribution,
            "transaction_or_residual": float(frame["portfolio_return"].sum() - existing_contribution - extended_contribution),
            "corr_cost": float(pd.to_numeric(frame["portfolio_return"], errors="coerce").corr(cost_returns)),
            "corr_qqq": float(pd.to_numeric(frame["portfolio_return"], errors="coerce").corr(qqq_returns)),
        }
        label, reason = _classify(row)
        row["attribution_label"] = label
        row["attribution_reason"] = reason
        summary_rows.append(row)

    if base_dates is None:
        raise RuntimeError("No run data loaded")
    _add_benchmark_rows(summary_rows, base_dates, market_returns)
    return pd.DataFrame(summary_rows), pd.concat(contribution_rows, ignore_index=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, contribution_all = _summarize_runs()

    summary_path = OUTPUT_DIR / "phase5_6_dual_view_summary.csv"
    contribution_path = OUTPUT_DIR / "phase5_6_dual_view_asset_contribution.csv"
    report_path = OUTPUT_DIR / "phase5_6_dual_view_audit.md"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    contribution_all.to_csv(contribution_path, index=False, encoding="utf-8-sig")

    display = _display_summary(summary)
    table_cols = [
        "run_code",
        "run",
        "sharpe",
        "annual_return",
        "max_drawdown",
        "avg_extended_weight",
        "existing_contribution",
        "extended_contribution",
        "top_avg_weight_asset",
        "top_avg_weight",
        "cap_active_rate",
        "corr_cost",
        "corr_qqq",
        "attribution_label",
    ]
    focus = summary[summary["run_code"].isin([spec.code for spec in RUN_SPECS])].copy()
    best = focus.sort_values("sharpe", ascending=False).iloc[0]
    dual = focus[focus["run_code"] == "37"].iloc[0]
    controls = focus[focus["run_code"].isin(["38", "39", "40"])]
    baseline = focus[focus["run_code"] == "33"].iloc[0]
    score = focus[focus["run_code"] == "34"].iloc[0]
    gated = focus[focus["run_code"] == "35"].iloc[0]
    mlp = focus[focus["run_code"] == "36"].iloc[0]
    controls_not_lower = controls[controls["sharpe"] >= float(dual["sharpe"])]
    candidate_like = focus[focus["attribution_label"] == "candidate_discovery"]

    top_contrib = contribution_all.sort_values(["run_code", "sum_contribution"], ascending=[True, False])
    top_contrib = top_contrib.groupby("run", as_index=False).head(3).copy()
    top_contrib["sum_contribution"] = top_contrib["sum_contribution"].map(_fmt_pct)
    top_contrib["avg_weight"] = top_contrib["avg_weight"].map(_fmt_pct)

    verdict_parts = []
    if float(dual["sharpe"]) > float(baseline["sharpe"]):
        verdict_parts.append("37 高于 no-LLM capped baseline")
    else:
        verdict_parts.append("37 未超过 no-LLM capped baseline")
    if float(dual["sharpe"]) > max(float(score["sharpe"]), float(gated["sharpe"]), float(mlp["sharpe"])):
        verdict_parts.append("37 高于 34/35/36 同协议对照")
    else:
        verdict_parts.append("37 未同时高于 34/35/36 同协议对照")
    if controls_not_lower.empty:
        verdict_parts.append("38/39/40 负控低于 37")
    else:
        verdict_parts.append(f"负控不低于 37：{', '.join(controls_not_lower['run'].tolist())}")
    if candidate_like.empty:
        verdict_parts.append("没有实验通过 candidate_discovery 归因门槛")
    else:
        verdict_parts.append(f"candidate_discovery 候选：{', '.join(candidate_like['run'].tolist())}")

    report = f"""# Phase 5/6 Dual-view Event-state Audit

## 目的

本审计只比较 capped action-channel 协议下的 33/34/35/36/37/38/39/40，避免把未 cap 的旧 encoder 结果混入双视图结论。

## 结论

{'; '.join(verdict_parts)}。

本轮 Sharpe 最高的是 `{best['run']}`，Sharpe=`{best['sharpe']:.4f}`，归因标签为 `{best['attribution_label']}`，原因是：{best['attribution_reason']}。

## 汇总表

{_markdown_table(display, table_cols)}

## 每个实验贡献最高的资产

{_markdown_table(top_contrib, ['run', 'asset', 'asset_group', 'sum_contribution', 'avg_weight'])}

## 判读规则

- 37 必须高于 33/34/35/36，且 38/39/40 不能复制 37，才可声称 dual-view evidence 有贡献。
- 如果 37 提升但仍归因为 `existing_concentration`，只能作为 action-channel 诊断，不是 candidate discovery。
- 如果任一 dual-view 负控不低于 37，不能声称模型学到了真实文本证据。

## 生成文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{contribution_path.relative_to(PROJECT_ROOT)}`
- `{report_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
