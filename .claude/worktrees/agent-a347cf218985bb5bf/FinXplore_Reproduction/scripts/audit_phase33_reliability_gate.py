"""Phase 3.3 reliability-gated evidence audit.

This compares the capped action-channel baselines, the Phase 3.2 reliability
variants, and the Phase 3.3 negative controls. It reuses the Phase 3.0
attribution utilities so capped and uncapped protocols are not mixed.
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
    RunSpec("34", "score-only-action-cap", "score_only_baseline"),
    RunSpec("41", "raw-concat-action-cap", "state_baseline"),
    RunSpec("42", "effective-score-action-cap", "state_baseline"),
    RunSpec("43", "coverage-pattern-only-action-cap", "coverage_baseline"),
    RunSpec("44", "reliability-gated-score-action-cap", "main"),
    RunSpec("44a", "reliability-gate-shuffle-date", "negative_control"),
    RunSpec("44b", "reliability-gate-shuffle-ticker", "negative_control"),
    RunSpec("44c", "reliability-gate-random-score", "negative_control"),
    RunSpec("44d", "reliability-gate-shuffle-no-news-mask", "negative_control"),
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


def _success_checks(summary: pd.DataFrame) -> list[str]:
    focus = summary[summary["run_code"].isin([spec.code for spec in RUN_SPECS])].copy()
    main = focus[focus["run_code"] == "44"].iloc[0]
    direct_baselines = focus[focus["run_code"].isin(["33", "34", "41", "42", "43"])]
    controls = focus[focus["run_code"].isin(["44a", "44b", "44c", "44d"])]

    checks = []
    checks.append(
        "PASS: 44 Sharpe is above 33/34/41/42/43"
        if float(main["sharpe"]) > float(direct_baselines["sharpe"].max())
        else "FAIL: 44 Sharpe does not beat all direct baselines"
    )
    checks.append(
        "PASS: 44 Sharpe is above 44a/44b/44c/44d"
        if float(main["sharpe"]) > float(controls["sharpe"].max())
        else "FAIL: at least one reliability negative control matches or beats 44"
    )
    checks.append(
        "PASS: 44 top average weight is <= 40%"
        if float(main["top_avg_weight"]) <= 0.40
        else "FAIL: 44 still has high single-asset concentration"
    )
    checks.append(
        "PASS: 44 is not classified as existing_concentration"
        if str(main["attribution_label"]) != "existing_concentration"
        else "FAIL: 44 is still classified as existing_concentration"
    )
    checks.append(
        "PASS: 44 extended contribution is positive"
        if float(main["extended_contribution"]) > 0.0
        else "FAIL: 44 extended contribution is not positive"
    )
    return checks


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, contribution_all = _summarize_runs()

    summary_path = OUTPUT_DIR / "phase3_3_reliability_gate_summary.csv"
    contribution_path = OUTPUT_DIR / "phase3_3_reliability_gate_asset_contribution.csv"
    report_path = OUTPUT_DIR / "phase3_3_reliability_gate_audit.md"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    contribution_all.to_csv(contribution_path, index=False, encoding="utf-8-sig")

    display = _display_summary(summary)
    table_cols = [
        "run_code",
        "run",
        "role",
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
    main_row = focus[focus["run_code"] == "44"].iloc[0]

    top_contrib = contribution_all.sort_values(["run_code", "sum_contribution"], ascending=[True, False])
    top_contrib = top_contrib.groupby("run", as_index=False).head(3).copy()
    top_contrib["sum_contribution"] = top_contrib["sum_contribution"].map(_fmt_pct)
    top_contrib["avg_weight"] = top_contrib["avg_weight"].map(_fmt_pct)

    checks = "\n".join(f"- {line}" for line in _success_checks(summary))
    report = f"""# Phase 3.3 Reliability Gate Audit

## 目的

本审计只比较 action-cap 协议下的 33/34/41/42/43/44/44a/44b/44c/44d，判断 reliability-gated LLM evidence 是否真的进入了 DQN action channel，而不是被 existing concentration 或负控复制。

## 结论

- 本批 Sharpe 最高的是 `{best['run']}`，Sharpe=`{best['sharpe']:.4f}`，归因标签为 `{best['attribution_label']}`。
- 44 的 Sharpe=`{main_row['sharpe']:.4f}`，MaxDD=`{_fmt_pct(float(main_row['max_drawdown']))}`，extended contribution=`{_fmt_pct(float(main_row['extended_contribution']))}`。

## 验收检查

{checks}

## 汇总表

{_markdown_table(display, table_cols)}

## 每个实验贡献最高的资产

{_markdown_table(top_contrib, ['run', 'asset', 'asset_group', 'sum_contribution', 'avg_weight'])}

## 输出文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{contribution_path.relative_to(PROJECT_ROOT)}`
- `{report_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {summary_path}")
    print(f"Wrote {contribution_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
