"""Phase 2.9 attribution audit for FinXplore encoder experiments.

This script is intentionally read-only with respect to result directories. It
loads completed test-step CSVs, aligns them with the cached market panel, and
estimates whether each run's test performance comes from candidate discovery,
existing-asset concentration, or broad market beta.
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
    RunSpec("09", "score-only", "strong_baseline"),
    RunSpec("23", "coverage-gated", "encoder_baseline"),
    RunSpec("25", "coverage-film", "failed_film"),
    RunSpec("26", "film-dqn-only", "diagnostic_success"),
    RunSpec("30", "film-fixed-kappa", "fixed_kappa"),
    RunSpec("31", "gated-fixed-kappa", "fixed_kappa_control"),
    RunSpec("32", "mlp-fixed-kappa", "fixed_kappa_control"),
]


def _find_run_dir(code: str) -> Path:
    candidates = [path for path in RESULTS_DIR.iterdir() if path.is_dir() and path.name.startswith(f"{code}_")]
    if not candidates:
        raise FileNotFoundError(f"No result directory found for run {code}")
    formal = [path for path in candidates if "快速验证" not in path.name and "smoke" not in path.name.lower()]
    candidates = formal or candidates
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_step_csv(run_dir: Path, prefer_test: bool = True) -> pd.DataFrame:
    frames: list[tuple[int, int, int, Path, pd.DataFrame]] = []
    for csv_path in run_dir.glob("*.csv"):
        frame = pd.read_csv(csv_path, encoding="utf-8-sig")
        if "date" not in frame.columns or "portfolio_return" not in frame.columns:
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        min_year = frame["date"].dropna().min().year if not frame["date"].dropna().empty else 0
        name_score = int("测试" in csv_path.name or "test" in csv_path.name.lower()) if prefer_test else 0
        period_score = int(min_year >= 2022) if prefer_test else 0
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


def _wealth_drawdown(returns: pd.Series) -> tuple[pd.Series, pd.Series, float]:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return wealth, drawdown, float(drawdown.min())


def _annualized_metrics(returns: pd.Series) -> dict[str, float]:
    returns = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    wealth, _, max_drawdown = _wealth_drawdown(returns)
    std = returns.std(ddof=1)
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_vol = float(std * np.sqrt(TRADING_DAYS))
    sharpe = float((returns.mean() / std) * np.sqrt(TRADING_DAYS)) if std else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown else 0.0
    return {
        "total_return": float(wealth.iloc[-1] - 1.0),
        "sum_daily_return": float(returns.sum()),
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }


def _portfolio_weight_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]


def _asset_from_weight_col(col: str) -> str:
    return col.replace("portfolio_weight_", "", 1)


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


def _daily_attribution(frame: pd.DataFrame, market_returns: pd.DataFrame, run: str) -> pd.DataFrame:
    merged = _align_with_market(frame, market_returns)
    rows: list[dict[str, Any]] = []
    weight_cols = _portfolio_weight_columns(frame)
    for _, row in merged.iterrows():
        asset_contrib: dict[str, float] = {}
        for weight_col in weight_cols:
            asset = _asset_from_weight_col(weight_col)
            if asset not in merged.columns:
                continue
            asset_contrib[asset] = float(row.get(weight_col, 0.0)) * float(row.get(asset, 0.0) or 0.0)
        if asset_contrib:
            top_asset, top_value = max(asset_contrib.items(), key=lambda item: item[1])
            worst_asset, worst_value = min(asset_contrib.items(), key=lambda item: item[1])
        else:
            top_asset, top_value, worst_asset, worst_value = "", 0.0, "", 0.0
        selected_asset = str(row.get("selected_asset", ""))
        rows.append(
            {
                "run": run,
                "date": row["date"],
                "portfolio_return": float(row["portfolio_return"]),
                "selected_asset": selected_asset,
                "accept": bool(_coerce_bool(pd.Series([row.get("accept", False)])).iloc[0]),
                "existing_contribution": float(sum(v for k, v in asset_contrib.items() if k not in EXTENDED_ASSETS)),
                "extended_contribution": float(sum(v for k, v in asset_contrib.items() if k in EXTENDED_ASSETS)),
                "selected_asset_contribution": float(asset_contrib.get(selected_asset, 0.0)),
                "top_contribution_asset": top_asset,
                "top_contribution_value": top_value,
                "worst_contribution_asset": worst_asset,
                "worst_contribution_value": worst_value,
            }
        )
    return pd.DataFrame(rows)


def _concentration_summary(frame: pd.DataFrame, contribution: pd.DataFrame) -> dict[str, Any]:
    weight_cols = _portfolio_weight_columns(frame)
    weights = frame[weight_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0) if weight_cols else pd.DataFrame(index=frame.index)
    hhi = (weights**2).sum(axis=1) if not weights.empty else pd.Series(0.0, index=frame.index)
    avg_weights = weights.mean().sort_values(ascending=False) if not weights.empty else pd.Series(dtype=float)
    top_contrib = contribution.sort_values("sum_contribution", ascending=False).head(1)
    top_abs_contrib = contribution.assign(abs_contribution=contribution["sum_contribution"].abs()).sort_values(
        "abs_contribution", ascending=False
    ).head(1)
    return {
        "avg_hhi": float(hhi.mean()),
        "max_hhi": float(hhi.max()),
        "top_avg_weight_asset": _asset_from_weight_col(avg_weights.index[0]) if not avg_weights.empty else "",
        "top_avg_weight": float(avg_weights.iloc[0]) if not avg_weights.empty else 0.0,
        "top_contribution_asset": str(top_contrib["asset"].iloc[0]) if not top_contrib.empty else "",
        "top_contribution": float(top_contrib["sum_contribution"].iloc[0]) if not top_contrib.empty else 0.0,
        "top_abs_contribution_asset": str(top_abs_contrib["asset"].iloc[0]) if not top_abs_contrib.empty else "",
        "top_abs_contribution": float(top_abs_contrib["sum_contribution"].iloc[0]) if not top_abs_contrib.empty else 0.0,
    }


def _selection_summary(frame: pd.DataFrame, daily_attr: pd.DataFrame) -> dict[str, Any]:
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    selected = frame["selected_asset"].astype(str) if "selected_asset" in frame.columns else pd.Series("", index=frame.index)
    top_selected = selected.value_counts(normalize=True).head(1)
    top_accepted = selected[accept].value_counts(normalize=True).head(1)
    return {
        "acceptance_rate": float(accept.mean()),
        "top_selected_asset": top_selected.index[0] if not top_selected.empty else "",
        "top_selected_share": float(top_selected.iloc[0]) if not top_selected.empty else 0.0,
        "top_accepted_asset": top_accepted.index[0] if not top_accepted.empty else "",
        "top_accepted_share": float(top_accepted.iloc[0]) if not top_accepted.empty else 0.0,
        "accepted_candidate_contribution": float(daily_attr.loc[daily_attr["accept"], "selected_asset_contribution"].sum()),
        "selected_candidate_contribution": float(daily_attr["selected_asset_contribution"].sum()),
    }


def _benchmark_returns(dates: pd.Series, market_returns: pd.DataFrame, ticker: str) -> pd.Series:
    date_index = pd.to_datetime(dates, errors="coerce")
    return market_returns.reindex(date_index)[ticker].reset_index(drop=True).fillna(0.0)


def _classify(row: dict[str, Any]) -> tuple[str, str]:
    total_abs = abs(float(row["sum_daily_return"])) + 1e-12
    existing_abs = abs(float(row["existing_contribution"]))
    extended_abs = abs(float(row["extended_contribution"]))
    top_weight = float(row["top_avg_weight"])
    corr_cost = abs(float(row.get("corr_cost", 0.0)))
    corr_qqq = abs(float(row.get("corr_qqq", 0.0)))
    extended = float(row["extended_contribution"])

    if extended > 0.03 and extended_abs > existing_abs and corr_cost < 0.75:
        return "candidate_discovery", "extended contribution dominates and is positive"
    if top_weight >= 0.60 or corr_cost >= 0.90 or existing_abs >= 0.75 * (existing_abs + extended_abs + 1e-12):
        return "existing_concentration", "performance is dominated by existing-asset exposure"
    if corr_qqq >= 0.80 and extended > 0:
        return "market_beta", "portfolio return is highly correlated with QQQ"
    if float(row["annual_volatility"]) < 0.18 and float(row["max_drawdown"]) > -0.25:
        return "risk_suppression", "risk is reduced but return source is weak"
    return "negative_or_unclear", "attribution does not support a clean candidate-discovery claim"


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
        "accepted_candidate_contribution",
        "selected_candidate_contribution",
        "top_contribution",
        "top_abs_contribution",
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
        row = {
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
            "accepted_candidate_contribution": np.nan,
            "selected_candidate_contribution": np.nan,
            "corr_cost": float(returns.corr(_benchmark_returns(base_dates, market_returns, "COST"))),
            "corr_qqq": float(returns.corr(_benchmark_returns(base_dates, market_returns, "QQQ"))),
            "avg_hhi": 1.0,
            "max_hhi": 1.0,
            "top_avg_weight_asset": ticker,
            "top_avg_weight": 1.0,
            "top_contribution_asset": ticker,
            "top_contribution": float(returns.sum()),
            "top_abs_contribution_asset": ticker,
            "top_abs_contribution": float(returns.sum()),
            "top_selected_asset": "",
            "top_selected_share": np.nan,
            "top_accepted_asset": "",
            "top_accepted_share": np.nan,
            "attribution_label": "benchmark",
            "attribution_reason": "single-asset benchmark",
        }
        summary_rows.append(row)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    market_returns = _load_market_returns()
    summary_rows: list[dict[str, Any]] = []
    contribution_rows: list[pd.DataFrame] = []
    key_day_rows: list[pd.DataFrame] = []
    base_dates: pd.Series | None = None

    for spec in RUN_SPECS:
        run_dir = _find_run_dir(spec.code)
        frame = _read_step_csv(run_dir)
        if base_dates is None:
            base_dates = frame["date"]
        daily_attr = _daily_attribution(frame, market_returns, spec.label)
        contribution = _contribution_frame(frame, market_returns)
        contribution["run_code"] = spec.code
        contribution["run"] = spec.label
        contribution["role"] = spec.role
        contribution_rows.append(contribution)

        existing_contribution = float(contribution.loc[contribution["asset_group"] == "existing", "sum_contribution"].sum())
        extended_contribution = float(contribution.loc[contribution["asset_group"] == "extended", "sum_contribution"].sum())
        weight_cols = _portfolio_weight_columns(frame)
        ext_cols = [col for col in weight_cols if _asset_from_weight_col(col) in EXTENDED_ASSETS]
        avg_extended_weight = float(frame[ext_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).mean()) if ext_cols else 0.0
        selected_weight = []
        for _, row in frame.iterrows():
            selected_asset = str(row.get("selected_asset", ""))
            selected_weight.append(float(row.get(f"portfolio_weight_{selected_asset}", 0.0)))

        cost_returns = _benchmark_returns(frame["date"], market_returns, "COST")
        qqq_returns = _benchmark_returns(frame["date"], market_returns, "QQQ")
        metrics = _annualized_metrics(frame["portfolio_return"])
        row = {
            "run_code": spec.code,
            "run": spec.label,
            "role": spec.role,
            "result_dir": run_dir.name,
            **metrics,
            **_selection_summary(frame, daily_attr),
            **_concentration_summary(frame, contribution),
            "avg_extended_weight": avg_extended_weight,
            "avg_selected_asset_weight": float(pd.Series(selected_weight).mean()),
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

        top_days = daily_attr.nlargest(5, "portfolio_return").copy()
        top_days["day_type"] = "top_return"
        bottom_days = daily_attr.nsmallest(5, "portfolio_return").copy()
        bottom_days["day_type"] = "bottom_return"
        key_day_rows.append(pd.concat([top_days, bottom_days], ignore_index=True))

    if base_dates is None:
        raise RuntimeError("No run data loaded")
    _add_benchmark_rows(summary_rows, base_dates, market_returns)

    summary = pd.DataFrame(summary_rows)
    contribution_all = pd.concat(contribution_rows, ignore_index=True)
    key_days = pd.concat(key_day_rows, ignore_index=True)

    summary_path = OUTPUT_DIR / "phase2_9_attribution_summary.csv"
    contribution_path = OUTPUT_DIR / "phase2_9_asset_contribution.csv"
    key_day_path = OUTPUT_DIR / "phase2_9_key_day_attribution.csv"
    report_path = OUTPUT_DIR / "phase2_9_attribution_audit.md"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    contribution_all.to_csv(contribution_path, index=False, encoding="utf-8-sig")
    key_days.to_csv(key_day_path, index=False, encoding="utf-8-sig")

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
        "corr_cost",
        "corr_qqq",
        "attribution_label",
    ]
    focus = summary[summary["run_code"].isin([spec.code for spec in RUN_SPECS])].copy()
    best = focus.sort_values("sharpe", ascending=False).iloc[0]
    candidate_like = focus[focus["attribution_label"] == "candidate_discovery"]
    existing_like = focus[focus["attribution_label"] == "existing_concentration"]
    top_contrib = contribution_all.sort_values(["run_code", "sum_contribution"], ascending=[True, False])
    top_contrib = top_contrib.groupby("run", as_index=False).head(3).copy()
    top_contrib["sum_contribution"] = top_contrib["sum_contribution"].map(_fmt_pct)
    top_contrib["avg_weight"] = top_contrib["avg_weight"].map(_fmt_pct)

    if candidate_like.empty:
        verdict = "当前强结果没有通过 candidate-discovery 归因门槛；继续堆 FiLM / encoder 的证据不足。"
    else:
        names = ", ".join(candidate_like["run"].tolist())
        verdict = f"存在候选发现候选路线：{names}；后续应优先对这些路线做负控和多 seed。"

    report = f"""# Phase 2.9 收益归因审计

## 目的

本审计只读取已有结果，不训练新模型。目标是判断 09、23、25、26、30、31、32 的测试收益来自 DQN 候选资产发现，还是来自 PPO existing 侧集中持仓或 QQQ / COST beta。

## 结论

{verdict}

本轮 Sharpe 最高的实验是 `{best['run']}`，Sharpe=`{best['sharpe']:.4f}`。但归因标签为 `{best['attribution_label']}`，原因是：{best['attribution_reason']}。

在 7 个被审计实验中，`existing_concentration` 标签数量为 {len(existing_like)}，`candidate_discovery` 标签数量为 {len(candidate_like)}。

## 总表

{_markdown_table(display, table_cols)}

## 每个实验贡献最高的资产

{_markdown_table(top_contrib, ['run', 'asset', 'asset_group', 'sum_contribution', 'avg_weight'])}

## 解释

- `existing_contribution` 和 `extended_contribution` 是用逐日组合权重乘以当日资产收益得到的近似贡献；与 `portfolio_return` 的差额主要来自交易成本、权重时点差异和数值残差。
- 如果某个实验 Sharpe 较高但 `top_avg_weight_asset` 高度集中，且 `corr_cost` 很高，应解释为 existing 侧集中暴露，而不是 LLM / encoder 候选发现。
- 如果 extended contribution 明显为正且超过 existing contribution，同时不过度依赖 COST / QQQ 相关性，才可以进入 candidate-discovery 后续验证。

## 生成文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{contribution_path.relative_to(PROJECT_ROOT)}`
- `{key_day_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
