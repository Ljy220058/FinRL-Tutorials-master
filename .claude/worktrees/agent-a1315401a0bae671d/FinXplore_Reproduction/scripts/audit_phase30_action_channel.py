"""Phase 3.0 action-channel cap audit for FinXplore experiments.

This script is read-only with respect to result directories. It compares the
four capped action-channel runs and checks whether returns still come from
existing-asset concentration or from accepted extended candidates.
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
MARKET_PANEL_PATH = PROJECT_ROOT / "data" / "processed" / "news_covered_18_5" / "market_panel_18_5.csv"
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


def _load_market_returns() -> pd.DataFrame:
    market = pd.read_csv(MARKET_PANEL_PATH, encoding="utf-8-sig")
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    returns = market.pivot_table(index="date", columns="tic", values="pct_change", aggfunc="last")
    return returns.sort_index()


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _asset_from_weight_col(col: str) -> str:
    return col.replace("portfolio_weight_", "", 1)


def _portfolio_weight_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]


def _wealth_drawdown(returns: pd.Series) -> tuple[pd.Series, float]:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return wealth, float(drawdown.min())


def _annualized_metrics(returns: pd.Series) -> dict[str, float]:
    returns = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    wealth, max_drawdown = _wealth_drawdown(returns)
    std = float(returns.std(ddof=1))
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_volatility = float(std * np.sqrt(TRADING_DAYS))
    sharpe = float((returns.mean() / std) * np.sqrt(TRADING_DAYS)) if std else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown else 0.0
    return {
        "total_return": float(wealth.iloc[-1] - 1.0),
        "sum_daily_return": float(returns.sum()),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }


def _align_with_market(frame: pd.DataFrame, market_returns: pd.DataFrame) -> pd.DataFrame:
    merged = frame.copy()
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    return merged.merge(market_returns, left_on="date", right_index=True, how="left", suffixes=("", "_market"))


def _contribution_frame(frame: pd.DataFrame, market_returns: pd.DataFrame) -> pd.DataFrame:
    merged = _align_with_market(frame, market_returns)
    rows: list[dict[str, Any]] = []
    for weight_col in _portfolio_weight_columns(frame):
        asset = _asset_from_weight_col(weight_col)
        if asset not in merged.columns:
            continue
        weight = pd.to_numeric(merged[weight_col], errors="coerce").fillna(0.0)
        asset_return = pd.to_numeric(merged[asset], errors="coerce").fillna(0.0)
        contribution = weight * asset_return
        rows.append(
            {
                "asset": asset,
                "asset_group": "extended" if asset in EXTENDED_ASSETS else "existing",
                "avg_weight": float(weight.mean()),
                "max_weight": float(weight.max()),
                "sum_contribution": float(contribution.sum()),
                "positive_contribution": float(contribution[contribution > 0].sum()),
                "negative_contribution": float(contribution[contribution < 0].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("sum_contribution", ascending=False).reset_index(drop=True)


def _selection_summary(frame: pd.DataFrame) -> dict[str, Any]:
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    selected = frame["selected_asset"].astype(str) if "selected_asset" in frame.columns else pd.Series("", index=frame.index)
    top_selected = selected.value_counts(normalize=True).head(1)
    top_accepted = selected[accept].value_counts(normalize=True).head(1)
    selected_weight = [
        float(row.get(f"portfolio_weight_{row.get('selected_asset', '')}", 0.0))
        for _, row in frame.iterrows()
    ]
    return {
        "acceptance_rate": float(accept.mean()),
        "top_selected_asset": top_selected.index[0] if not top_selected.empty else "",
        "top_selected_share": float(top_selected.iloc[0]) if not top_selected.empty else 0.0,
        "top_accepted_asset": top_accepted.index[0] if not top_accepted.empty else "",
        "top_accepted_share": float(top_accepted.iloc[0]) if not top_accepted.empty else 0.0,
        "avg_selected_asset_weight": float(pd.Series(selected_weight).mean()),
    }


def _concentration_summary(frame: pd.DataFrame, contribution: pd.DataFrame) -> dict[str, Any]:
    weight_cols = _portfolio_weight_columns(frame)
    weights = frame[weight_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0) if weight_cols else pd.DataFrame(index=frame.index)
    hhi = (weights**2).sum(axis=1) if not weights.empty else pd.Series(0.0, index=frame.index)
    avg_weights = weights.mean().sort_values(ascending=False) if not weights.empty else pd.Series(dtype=float)
    top_contrib = contribution.sort_values("sum_contribution", ascending=False).head(1)
    return {
        "avg_hhi": float(hhi.mean()),
        "max_hhi": float(hhi.max()),
        "top_avg_weight_asset": _asset_from_weight_col(avg_weights.index[0]) if not avg_weights.empty else "",
        "top_avg_weight": float(avg_weights.iloc[0]) if not avg_weights.empty else 0.0,
        "top_contribution_asset": str(top_contrib["asset"].iloc[0]) if not top_contrib.empty else "",
        "top_contribution": float(top_contrib["sum_contribution"].iloc[0]) if not top_contrib.empty else 0.0,
    }


def _cap_summary(frame: pd.DataFrame) -> dict[str, Any]:
    active = _coerce_bool(frame["existing_weight_cap_active"]) if "existing_weight_cap_active" in frame.columns else pd.Series(False, index=frame.index)
    before = pd.to_numeric(frame.get("max_existing_weight_before_cap", pd.Series(np.nan, index=frame.index)), errors="coerce")
    after = pd.to_numeric(frame.get("max_existing_weight_after_cap", pd.Series(np.nan, index=frame.index)), errors="coerce")
    cap_value = pd.to_numeric(frame.get("existing_weight_cap_value", pd.Series(np.nan, index=frame.index)), errors="coerce")
    return {
        "cap_active_rate": float(active.mean()),
        "cap_value": float(cap_value.dropna().iloc[0]) if not cap_value.dropna().empty else np.nan,
        "avg_max_existing_before_cap": float(before.mean()),
        "max_existing_before_cap": float(before.max()),
        "avg_max_existing_after_cap": float(after.mean()),
        "max_existing_after_cap": float(after.max()),
    }


def _benchmark_returns(dates: pd.Series, market_returns: pd.DataFrame, ticker: str) -> pd.Series:
    date_index = pd.to_datetime(dates, errors="coerce")
    return market_returns.reindex(date_index)[ticker].reset_index(drop=True).fillna(0.0)


def _classify(row: dict[str, Any]) -> tuple[str, str]:
    existing_abs = abs(float(row["existing_contribution"]))
    extended_abs = abs(float(row["extended_contribution"]))
    top_weight = float(row["top_avg_weight"])
    corr_cost = abs(float(row.get("corr_cost", 0.0)))
    corr_qqq = abs(float(row.get("corr_qqq", 0.0)))
    extended = float(row["extended_contribution"])

    if extended > 0.03 and extended_abs > existing_abs and top_weight < 0.60 and corr_cost < 0.75:
        return "candidate_discovery", "extended contribution is positive and dominates after the cap"
    if top_weight >= 0.60 or corr_cost >= 0.90 or existing_abs >= 0.75 * (existing_abs + extended_abs + 1e-12):
        return "existing_concentration", "performance is still dominated by existing-asset exposure"
    if corr_qqq >= 0.80 and extended > 0:
        return "market_beta", "portfolio return remains highly correlated with QQQ"
    if extended > 0:
        return "mixed_candidate_signal", "extended assets contribute positively but do not dominate"
    return "negative_or_unclear", "candidate contribution is negative or too weak"


def _fmt_pct(value: float) -> str:
    return "" if pd.isna(value) else f"{value * 100:.2f}%"


def _fmt_num(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.4f}"


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    rows = [columns, ["---"] * len(columns)]
    for _, row in frame[columns].iterrows():
        rows.append([str(row[col]) for col in columns])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _display_summary(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary.copy()
    percent_cols = [
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "calmar",
        "acceptance_rate",
        "avg_extended_weight",
        "avg_selected_asset_weight",
        "top_avg_weight",
        "existing_contribution",
        "extended_contribution",
        "cap_active_rate",
        "avg_max_existing_before_cap",
        "avg_max_existing_after_cap",
        "max_existing_after_cap",
    ]
    for col in percent_cols:
        if col in display:
            display[col] = display[col].map(_fmt_pct)
    for col in ["sharpe", "corr_cost", "corr_qqq"]:
        if col in display:
            display[col] = display[col].map(_fmt_num)
    return display


def _add_benchmark_rows(summary_rows: list[dict[str, Any]], base_dates: pd.Series, market_returns: pd.DataFrame) -> None:
    for ticker in ["COST", "QQQ"]:
        returns = _benchmark_returns(base_dates, market_returns, ticker)
        metrics = _annualized_metrics(returns)
        summary_rows.append(
            {
                "run_code": f"BH_{ticker}",
                "run": f"{ticker}-buy-and-hold",
                "role": "benchmark",
                "result_dir": "market_panel_18_5.csv",
                **metrics,
                "acceptance_rate": np.nan,
                "avg_extended_weight": 1.0 if ticker in EXTENDED_ASSETS else 0.0,
                "avg_selected_asset_weight": np.nan,
                "existing_contribution": float(returns.sum()) if ticker not in EXTENDED_ASSETS else 0.0,
                "extended_contribution": float(returns.sum()) if ticker in EXTENDED_ASSETS else 0.0,
                "corr_cost": float(returns.corr(_benchmark_returns(base_dates, market_returns, "COST"))),
                "corr_qqq": float(returns.corr(_benchmark_returns(base_dates, market_returns, "QQQ"))),
                "avg_hhi": 1.0,
                "max_hhi": 1.0,
                "top_avg_weight_asset": ticker,
                "top_avg_weight": 1.0,
                "top_contribution_asset": ticker,
                "top_contribution": float(returns.sum()),
                "cap_active_rate": np.nan,
                "cap_value": np.nan,
                "avg_max_existing_before_cap": np.nan,
                "max_existing_before_cap": np.nan,
                "avg_max_existing_after_cap": np.nan,
                "max_existing_after_cap": np.nan,
                "top_selected_asset": "",
                "top_selected_share": np.nan,
                "top_accepted_asset": "",
                "top_accepted_share": np.nan,
                "attribution_label": "benchmark",
                "attribution_reason": "single-asset benchmark",
            }
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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

    summary = pd.DataFrame(summary_rows)
    contribution_all = pd.concat(contribution_rows, ignore_index=True)

    summary_path = OUTPUT_DIR / "phase3_0_action_channel_summary.csv"
    contribution_path = OUTPUT_DIR / "phase3_0_action_channel_asset_contribution.csv"
    report_path = OUTPUT_DIR / "phase3_0_action_channel_audit.md"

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
        "max_existing_after_cap",
        "corr_cost",
        "corr_qqq",
        "attribution_label",
    ]
    focus = summary[summary["run_code"].isin([spec.code for spec in RUN_SPECS])].copy()
    best = focus.sort_values("sharpe", ascending=False).iloc[0]
    candidate_like = focus[focus["attribution_label"] == "candidate_discovery"]
    llm_like = focus[focus["run_code"].isin(["34", "35", "36"])]
    negative_controls = focus[focus["run_code"].isin(["34a", "34b", "34c"])]
    no_llm = focus[focus["run_code"] == "33"].iloc[0]
    better_than_no_llm = llm_like[llm_like["sharpe"] > float(no_llm["sharpe"])]
    real_score = focus[focus["run_code"] == "34"].iloc[0]
    controls_beating_real_score = negative_controls[negative_controls["sharpe"] >= float(real_score["sharpe"])]
    top_contrib = contribution_all.sort_values(["run_code", "sum_contribution"], ascending=[True, False])
    top_contrib = top_contrib.groupby("run", as_index=False).head(3).copy()
    top_contrib["sum_contribution"] = top_contrib["sum_contribution"].map(_fmt_pct)
    top_contrib["avg_weight"] = top_contrib["avg_weight"].map(_fmt_pct)

    if candidate_like.empty:
        verdict = "当前 capped action-channel 结果尚未通过 candidate-discovery 门槛。"
    else:
        verdict = f"存在候选发现迹象：{', '.join(candidate_like['run'].tolist())}。"
    if better_than_no_llm.empty:
        comparison = "没有 LLM/encoder capped 路线跑赢 no-LLM capped baseline。"
    else:
        comparison = f"跑赢 no-LLM capped baseline 的路线：{', '.join(better_than_no_llm['run'].tolist())}。"
    if controls_beating_real_score.empty:
        control_verdict = "34 的真实 score-only capped 路线高于 34a/34b/34c 负控。"
    else:
        control_verdict = (
            "至少一个 34 系列负控不低于真实 score-only capped 路线："
            f"{', '.join(controls_beating_real_score['run'].tolist())}。"
        )

    report = f"""# Phase 3.0 Action-Channel Concentration Audit

## 目的

本审计只读取 33-36 的已完成测试结果，检查 `max_existing_weight=0.35` 后，PPO existing 侧单资产集中暴露是否被压住，以及 LLM / encoder 候选资产是否真正贡献收益。

## 结论

{verdict}

{comparison}

{control_verdict}

本轮 Sharpe 最高的是 `{best['run']}`，Sharpe=`{best['sharpe']:.4f}`，归因标签为 `{best['attribution_label']}`，原因是：{best['attribution_reason']}。

## 汇总表

{_markdown_table(display, table_cols)}

## 每个实验贡献最高的资产

{_markdown_table(top_contrib, ['run', 'asset', 'asset_group', 'sum_contribution', 'avg_weight'])}

## 判读规则

- 如果 `top_avg_weight` 仍高于 60%，或与 COST 高度相关，则仍判为 `existing_concentration`。
- 如果 `extended_contribution > 0` 且超过 existing 贡献，同时不依赖单一 existing 暴露，才判为 `candidate_discovery`。
- 如果 QQQ 相关性很高但 extended 贡献为正，则先判为 `market_beta`，不能直接声称候选发现。

## 生成文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{contribution_path.relative_to(PROJECT_ROOT)}`
- `{report_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
