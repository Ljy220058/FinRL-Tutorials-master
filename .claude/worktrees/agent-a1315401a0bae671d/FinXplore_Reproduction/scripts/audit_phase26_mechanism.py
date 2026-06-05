"""Audit Phase 2.6 DQN-only encoder experiments.

This script reads local result CSVs for experiments 26-29 and writes a
reproducible mechanism audit under docs/experiment_logs. It intentionally does
not retrain models or modify result directories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "experiment_logs"
EXTENDED_ASSETS = ["GLD", "QQQ", "USO", "XLE", "XLF"]
TRADING_DAYS = 252


@dataclass(frozen=True)
class RunSpec:
    code: str
    label: str
    role: str


RUN_SPECS = [
    RunSpec("26", "FiLM-DQN-only", "main"),
    RunSpec("27", "Gated-DQN-only", "control"),
    RunSpec("28", "MLP-DQN-only", "control"),
    RunSpec("29", "Raw-structured-DQN-only", "control"),
]


def _find_run_dir(code: str) -> Path:
    candidates = [path for path in RESULTS_DIR.iterdir() if path.is_dir() and path.name.startswith(f"{code}_")]
    if not candidates:
        raise FileNotFoundError(f"No result directory found for run {code}")
    # Run 26 has a smoke directory and a formal directory; the formal directory
    # is the later one in the current experiment sequence.
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_test_csv(run_dir: Path) -> pd.DataFrame:
    csv_frames: list[tuple[Path, pd.DataFrame]] = []
    for candidate in run_dir.iterdir():
        if candidate.suffix.lower() != ".csv":
            continue
        frame = pd.read_csv(candidate)
        if "date" not in frame.columns or "portfolio_return" not in frame.columns:
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        csv_frames.append((candidate, frame))
    if not csv_frames:
        raise FileNotFoundError(f"No step-metric CSV found under {run_dir}")

    test_like = [
        (path, frame)
        for path, frame in csv_frames
        if frame["date"].dropna().min() is not pd.NaT and frame["date"].dropna().min().year >= 2022
    ]
    if test_like:
        return test_like[0][1]
    return min(csv_frames, key=lambda item: len(item[1]))[1]


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _wealth_and_drawdown(returns: pd.Series) -> tuple[pd.Series, pd.Series, float, int, int]:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    running_peak = wealth.cummax()
    drawdown = wealth / running_peak - 1.0
    mdd = float(drawdown.min())
    end_idx = drawdown.idxmin()
    peak_slice = wealth.loc[:end_idx]
    start_idx = peak_slice.idxmax()
    return wealth, drawdown, mdd, int(start_idx), int(end_idx)


def _annualized_metrics(frame: pd.DataFrame) -> dict[str, float]:
    returns = frame["portfolio_return"].astype(float).fillna(0.0)
    wealth, _, mdd, _, _ = _wealth_and_drawdown(returns)
    periods = max(len(returns), 1)
    total_return = float(wealth.iloc[-1] - 1.0)
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_vol = float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = float((returns.mean() / returns.std(ddof=1)) * np.sqrt(TRADING_DAYS)) if returns.std(ddof=1) else 0.0
    calmar = float(annual_return / abs(mdd)) if mdd else 0.0
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
    }


def _selection_summary(frame: pd.DataFrame) -> dict[str, float | str]:
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    selected = frame["selected_asset"].astype(str)
    top_selected = selected.value_counts(normalize=True).head(1)
    top_accepted = selected[accept].value_counts(normalize=True).head(1)
    return {
        "acceptance_rate": float(accept.mean()),
        "top_selected_asset": top_selected.index[0] if not top_selected.empty else "",
        "top_selected_share": float(top_selected.iloc[0]) if not top_selected.empty else 0.0,
        "top_accepted_asset": top_accepted.index[0] if not top_accepted.empty else "",
        "top_accepted_share": float(top_accepted.iloc[0]) if not top_accepted.empty else 0.0,
    }


def _weight_summary(frame: pd.DataFrame) -> dict[str, float | str]:
    portfolio_cols = [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]
    weight_frame = frame[portfolio_cols].astype(float).fillna(0.0) if portfolio_cols else pd.DataFrame(index=frame.index)
    ext_cols = [f"portfolio_weight_{asset}" for asset in EXTENDED_ASSETS if f"portfolio_weight_{asset}" in weight_frame.columns]
    extended_weight = weight_frame[ext_cols].sum(axis=1) if ext_cols else pd.Series(0.0, index=frame.index)
    hhi = (weight_frame**2).sum(axis=1) if not weight_frame.empty else pd.Series(0.0, index=frame.index)
    avg_asset_weights = weight_frame.mean().sort_values(ascending=False) if not weight_frame.empty else pd.Series(dtype=float)
    selected_weight = []
    for _, row in frame.iterrows():
        asset = str(row.get("selected_asset", ""))
        selected_weight.append(float(row.get(f"portfolio_weight_{asset}", 0.0)))
    selected_weight_series = pd.Series(selected_weight)
    return {
        "avg_ppo_kappa": float(pd.to_numeric(frame.get("ppo_kappa", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).mean()),
        "max_ppo_kappa": float(pd.to_numeric(frame.get("ppo_kappa", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).max()),
        "avg_extended_weight": float(extended_weight.mean()),
        "max_extended_weight": float(extended_weight.max()),
        "avg_hhi": float(hhi.mean()),
        "max_hhi": float(hhi.max()),
        "top_avg_weight_asset": avg_asset_weights.index[0].replace("portfolio_weight_", "") if not avg_asset_weights.empty else "",
        "top_avg_weight": float(avg_asset_weights.iloc[0]) if not avg_asset_weights.empty else 0.0,
        "avg_selected_asset_weight": float(selected_weight_series.mean()),
        "max_selected_asset_weight": float(selected_weight_series.max()),
    }


def _load_ticker_returns(ticker: str, dates: pd.Series) -> pd.DataFrame:
    market = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "news_covered_18_5" / "market_panel_18_5.csv")
    market["date"] = pd.to_datetime(market["date"], errors="coerce")
    ticker_frame = market.loc[market["tic"] == ticker, ["date", "pct_change"]].copy()
    ticker_frame = ticker_frame.rename(columns={"pct_change": f"{ticker}_return"})
    date_frame = pd.DataFrame({"date": pd.to_datetime(dates, errors="coerce")})
    return date_frame.merge(ticker_frame, on="date", how="left")


def _benchmark_summary(frame: pd.DataFrame, ticker: str = "COST") -> dict[str, float]:
    ticker_returns = _load_ticker_returns(ticker, frame["date"])
    merged = frame[["date", "portfolio_return"]].merge(ticker_returns, on="date", how="left")
    bench_col = f"{ticker}_return"
    merged[bench_col] = pd.to_numeric(merged[bench_col], errors="coerce").fillna(0.0)
    metrics = _annualized_metrics(pd.DataFrame({"portfolio_return": merged[bench_col]}))
    return {
        f"{ticker.lower()}_bh_sharpe": metrics["sharpe"],
        f"{ticker.lower()}_bh_annual_return": metrics["annual_return"],
        f"{ticker.lower()}_bh_max_drawdown": metrics["max_drawdown"],
        f"portfolio_{ticker.lower()}_return_corr": float(merged["portfolio_return"].corr(merged[bench_col])),
        f"portfolio_{ticker.lower()}_mean_abs_diff": float((merged["portfolio_return"] - merged[bench_col]).abs().mean()),
    }


def _return_concentration(frame: pd.DataFrame) -> dict[str, float | str]:
    returns = frame["portfolio_return"].astype(float).fillna(0.0)
    log_returns = np.log1p(returns)
    positive = log_returns[log_returns > 0].sort_values(ascending=False)
    negative = log_returns[log_returns < 0].sort_values()
    top5_positive_share = float(positive.head(5).sum() / positive.sum()) if positive.sum() else 0.0
    top10_positive_share = float(positive.head(10).sum() / positive.sum()) if positive.sum() else 0.0
    worst5_negative_share = float(negative.head(5).sum() / negative.sum()) if negative.sum() else 0.0
    wealth, _, _, dd_start, dd_end = _wealth_and_drawdown(returns)
    return {
        "final_wealth": float(wealth.iloc[-1]),
        "top5_positive_log_share": top5_positive_share,
        "top10_positive_log_share": top10_positive_share,
        "worst5_negative_log_share": worst5_negative_share,
        "max_drawdown_start": str(frame.loc[dd_start, "date"].date()) if dd_start in frame.index else "",
        "max_drawdown_end": str(frame.loc[dd_end, "date"].date()) if dd_end in frame.index else "",
    }


def _evidence_summary(frame: pd.DataFrame) -> dict[str, float]:
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    evidence_cols = ["evidence_quality", "selected_confidence", "selected_ticker_relevance", "selected_no_news_mask"]
    numeric = {col: pd.to_numeric(frame[col], errors="coerce") for col in evidence_cols if col in frame.columns}
    result: dict[str, float] = {}
    for col, series in numeric.items():
        result[f"{col}_mean"] = float(series.mean())
        result[f"{col}_accepted_mean"] = float(series[accept].mean()) if accept.any() else float("nan")
        result[f"{col}_rejected_mean"] = float(series[~accept].mean()) if (~accept).any() else float("nan")
    if "evidence_quality" in numeric and "portfolio_return" in frame.columns:
        result["evidence_return_corr"] = float(numeric["evidence_quality"].corr(frame["portfolio_return"].astype(float)))
    if "delta_sr" in frame.columns and "evidence_quality" in numeric:
        result["evidence_delta_sr_corr"] = float(numeric["evidence_quality"].corr(frame["delta_sr"].astype(float)))
    return result


def _asset_distribution(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    selected = frame["selected_asset"].astype(str)
    rows = []
    for asset, share in selected.value_counts(normalize=True).items():
        rows.append({"run": label, "subset": "all_selected", "asset": asset, "share": float(share)})
    for asset, share in selected[accept].value_counts(normalize=True).items():
        rows.append({"run": label, "subset": "accepted", "asset": asset, "share": float(share)})
    return pd.DataFrame(rows)


def _top_return_days(frame: pd.DataFrame, label: str, count: int = 10) -> pd.DataFrame:
    cols = ["date", "portfolio_return", "selected_asset", "accept", "evidence_quality", "selected_no_news_mask"]
    available = [col for col in cols if col in frame.columns]
    best = frame.nlargest(count, "portfolio_return")[available].copy()
    best["run"] = label
    best["rank_type"] = "best"
    worst = frame.nsmallest(count, "portfolio_return")[available].copy()
    worst["run"] = label
    worst["rank_type"] = "worst"
    return pd.concat([best, worst], ignore_index=True)


def _excess_return_days(frames: dict[str, pd.DataFrame], base_label: str = "FiLM-DQN-only") -> pd.DataFrame:
    base = frames[base_label][["date", "portfolio_return"]].rename(columns={"portfolio_return": "base_return"})
    rows = []
    for label, frame in frames.items():
        if label == base_label:
            continue
        other = frame[["date", "portfolio_return"]].rename(columns={"portfolio_return": "control_return"})
        merged = base.merge(other, on="date", how="inner")
        merged["excess_return"] = merged["base_return"] - merged["control_return"]
        for rank_type, ranked in (
            ("best_excess", merged.nlargest(10, "excess_return")),
            ("worst_excess", merged.nsmallest(10, "excess_return")),
        ):
            for _, row in ranked.iterrows():
                rows.append(
                    {
                        "control": label,
                        "rank_type": rank_type,
                        "date": row["date"],
                        "base_return": row["base_return"],
                        "control_return": row["control_return"],
                        "excess_return": row["excess_return"],
                    }
                )
    return pd.DataFrame(rows)


def _format_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    subset = frame[columns].copy()
    return subset.to_markdown(index=False)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    run_dirs: dict[str, Path] = {}
    summary_rows = []
    asset_rows = []
    weight_rows = []
    top_day_frames = []

    for spec in RUN_SPECS:
        run_dir = _find_run_dir(spec.code)
        frame = _read_test_csv(run_dir).copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.sort_values("date").reset_index(drop=True)
        metrics = _annualized_metrics(frame)
        selection = _selection_summary(frame)
        weights = _weight_summary(frame)
        concentration = _return_concentration(frame)
        evidence = _evidence_summary(frame)
        row = {
            "run_code": spec.code,
            "run": spec.label,
            "role": spec.role,
            "result_dir": run_dir.name,
            **metrics,
            **selection,
            **weights,
            **concentration,
            **evidence,
            **_benchmark_summary(frame, "COST"),
        }
        summary_rows.append(row)
        frames[spec.label] = frame
        run_dirs[spec.label] = run_dir
        asset_rows.append(_asset_distribution(frame, spec.label))
        top_day_frames.append(_top_return_days(frame, spec.label))

        portfolio_cols = [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]
        if portfolio_cols:
            avg_weights = frame[portfolio_cols].astype(float).fillna(0.0).mean().reset_index()
            avg_weights.columns = ["asset", "avg_weight"]
            avg_weights["asset"] = avg_weights["asset"].str.replace("portfolio_weight_", "", regex=False)
            avg_weights["run"] = spec.label
            weight_rows.append(avg_weights[["run", "asset", "avg_weight"]])

    summary = pd.DataFrame(summary_rows)
    asset_distribution = pd.concat(asset_rows, ignore_index=True)
    avg_weights = pd.concat(weight_rows, ignore_index=True)
    top_days = pd.concat(top_day_frames, ignore_index=True)
    excess_days = _excess_return_days(frames)

    summary_path = OUTPUT_DIR / "phase2_7_mechanism_summary.csv"
    asset_path = OUTPUT_DIR / "phase2_7_asset_selection_distribution.csv"
    weights_path = OUTPUT_DIR / "phase2_7_average_portfolio_weights.csv"
    top_days_path = OUTPUT_DIR / "phase2_7_top_return_days.csv"
    excess_path = OUTPUT_DIR / "phase2_7_film_excess_return_days.csv"
    report_path = OUTPUT_DIR / "phase2_7_mechanism_audit.md"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    asset_distribution.to_csv(asset_path, index=False, encoding="utf-8-sig")
    avg_weights.to_csv(weights_path, index=False, encoding="utf-8-sig")
    top_days.to_csv(top_days_path, index=False, encoding="utf-8-sig")
    excess_days.to_csv(excess_path, index=False, encoding="utf-8-sig")

    display = summary.copy()
    for col in [
        "total_return",
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "calmar",
        "acceptance_rate",
        "top_selected_share",
        "top_accepted_share",
        "avg_extended_weight",
        "max_extended_weight",
        "avg_ppo_kappa",
        "max_ppo_kappa",
        "avg_hhi",
        "top_avg_weight",
        "avg_selected_asset_weight",
        "top5_positive_log_share",
        "top10_positive_log_share",
        "worst5_negative_log_share",
        "evidence_quality_mean",
        "evidence_quality_accepted_mean",
        "selected_no_news_mask_mean",
        "selected_no_news_mask_accepted_mean",
        "cost_bh_annual_return",
        "cost_bh_max_drawdown",
        "portfolio_cost_mean_abs_diff",
    ]:
        if col in display:
            display[col] = display[col].map(lambda value: _format_pct(float(value)) if pd.notna(value) else "")
    display["sharpe"] = display["sharpe"].map(lambda value: f"{float(value):.4f}")
    display["calmar"] = summary["calmar"].map(lambda value: f"{float(value):.4f}")
    if "cost_bh_sharpe" in display:
        display["cost_bh_sharpe"] = display["cost_bh_sharpe"].map(lambda value: f"{float(value):.4f}")
    if "portfolio_cost_return_corr" in display:
        display["portfolio_cost_return_corr"] = display["portfolio_cost_return_corr"].map(lambda value: f"{float(value):.4f}")

    film = summary.loc[summary["run"] == "FiLM-DQN-only"].iloc[0]
    gated = summary.loc[summary["run"] == "Gated-DQN-only"].iloc[0]
    mlp = summary.loc[summary["run"] == "MLP-DQN-only"].iloc[0]
    raw = summary.loc[summary["run"] == "Raw-structured-DQN-only"].iloc[0]

    film_assets = asset_distribution[(asset_distribution["run"] == "FiLM-DQN-only") & (asset_distribution["subset"] == "all_selected")]
    film_assets = film_assets.sort_values("share", ascending=False).head(5).copy()
    film_assets["share"] = film_assets["share"].map(_format_pct)

    film_accepted_assets = asset_distribution[(asset_distribution["run"] == "FiLM-DQN-only") & (asset_distribution["subset"] == "accepted")]
    film_accepted_assets = film_accepted_assets.sort_values("share", ascending=False).head(5).copy()
    film_accepted_assets["share"] = film_accepted_assets["share"].map(_format_pct)

    report = f"""# Phase 2.7 机制审计：FiLM DQN-only

## 审计范围

本审计只读取 Phase 2.6 已完成实验的测试集逐步指标，不重新训练模型，也不修改 `results/` 结果目录。对比对象如下：

- `26`：FiLM-DQN-only 主路线。
- `27`：coverage-gated DQN-only 对照。
- `28`：参数匹配 MLP DQN-only 对照。
- `29`：原始结构化 state DQN-only 对照。

## 主结论

DQN-only 协议修复在数值上有效：`26` 的 Sharpe 为 `{film['sharpe']:.4f}`，高于 `27` 的 `{gated['sharpe']:.4f}`、`28` 的 `{mlp['sharpe']:.4f}` 和 `29` 的 `{raw['sharpe']:.4f}`。由于参数匹配 MLP 的 `28` 仍然较弱，这个提升不是简单由参数量解释。

但是机制审计改变了这个结果的解释：`26` 的扩展资产实际仓位几乎为 0。平均 extended weight 为 `{_format_pct(film['avg_extended_weight'])}`，最大 extended weight 为 `{_format_pct(film['max_extended_weight'])}`，平均 `ppo_kappa` 为 `{_format_pct(film['avg_ppo_kappa'])}`。与此同时，`26` 最大的 existing 平均仓位是 `{film['top_avg_weight_asset']}`，平均权重达到 `{_format_pct(film['top_avg_weight'])}`。

因此，当前 `26` 不能作为“FiLM 改善候选资产发现”的强证据。更准确的表述是：在 DQN-only FiLM 协议下，策略最终主要表现为 PPO 对 existing 资产 COST 的集中配置。

## 总览表

{_markdown_table(display, ['run_code', 'run', 'sharpe', 'annual_return', 'annual_volatility', 'max_drawdown', 'calmar', 'acceptance_rate', 'avg_ppo_kappa', 'avg_extended_weight', 'max_extended_weight', 'top_selected_asset', 'top_selected_share', 'top_avg_weight_asset', 'top_avg_weight', 'avg_hhi'])}

## COST 集中度检查

`26` 与 COST 暴露高度一致。其平均权重最高的资产是 `{film['top_avg_weight_asset']}`，平均组合权重为 `{_format_pct(film['top_avg_weight'])}`。`26` 与 COST buy-and-hold 的日收益相关性为 `{film['portfolio_cost_return_corr']:.4f}`，日收益平均绝对差仅 `{_format_pct(film['portfolio_cost_mean_abs_diff'])}`。

同一测试期内，COST buy-and-hold 的 Sharpe 为 `{film['cost_bh_sharpe']:.4f}`，年化收益为 `{_format_pct(film['cost_bh_annual_return'])}`，最大回撤为 `{_format_pct(film['cost_bh_max_drawdown'])}`。

这意味着，在观察到非零且有意义的候选资产配置前，不能把 `26` 的收益归因于 LLM/FiLM 驱动的 extended candidate 发现。

## 选择机制

`26` 比对照更“挑”：接纳率为 `{_format_pct(film['acceptance_rate'])}`，而 `27` 为 `{_format_pct(gated['acceptance_rate'])}`，`28` 为 `{_format_pct(mlp['acceptance_rate'])}`，`29` 为 `{_format_pct(raw['acceptance_rate'])}`。这说明 FiLM 确实改变了 DQN 的候选资产过滤行为，但该行为目前几乎没有进入实际组合权重。

`26` 的 Top selected assets：

{_markdown_table(film_assets, ['asset', 'share'])}

`26` 的 Top accepted assets：

{_markdown_table(film_accepted_assets, ['asset', 'share'])}

## Evidence Quality

`26` 的 selected evidence quality 均值为 `{_format_pct(film['evidence_quality_mean'])}`，accepted evidence quality 均值为 `{_format_pct(film['evidence_quality_accepted_mean'])}`。accepted no-news rate 为 `{_format_pct(film['selected_no_news_mask_accepted_mean'])}`。

这些字段对理解 DQN 选择有用，但由于 `ppo_kappa` 接近 0，它们目前对真实组合收益几乎没有直接影响。

## 收益集中度

`26` 中，收益最高的 5 个正 log-return 日贡献了正收益的 `{_format_pct(film['top5_positive_log_share'])}`，前 10 个正收益日贡献 `{_format_pct(film['top10_positive_log_share'])}`。最大回撤窗口为 `{film['max_drawdown_start']}` 到 `{film['max_drawdown_end']}`。

这说明当前结果不是单纯靠极少数收益日撑起来，但最大回撤仍然较大，需要继续检查风险暴露。

## 解释

Phase 2.6 比 Phase 2.5 更干净，因为 `include_existing_state=false` 时 PPO 不再被 event encoder 意外改写。在这个修复后的协议下，FiLM 确实改变了 DQN 的候选资产选择，但 PPO 把 `kappa` 学到接近 0，导致 DQN 选择几乎不会变成实际 portfolio weight。

剩余问题比“多 seed 稳不稳定”更根本：当前架构允许 PPO 基本忽略 DQN 的候选资产加入。这会阻断“FiLM 改善机会发现”的论文主张。

## 下一步建议

暂时不要直接跑 multi-seed。应先修复或诊断 action channel，让被选中的候选资产产生可测的组合影响。下一步实验应从以下三者中选一个：

- 对 `26`、`27`、`28` 做 fixed-kappa evaluation，测试“候选资产被强制进入组合时，FiLM 选择是否真的有价值”。
- 做 minimum-kappa 或 candidate-weight floor 诊断，但必须明确标记为诊断实验，不作为最终策略。
- 做 DQN contribution replay analysis，在 accepted candidate weight 下重算收益。

只有当 candidate allocation 出现非平凡实际权重后，才值得跑 multi-seed confirmation。

## 生成文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{asset_path.relative_to(PROJECT_ROOT)}`
- `{weights_path.relative_to(PROJECT_ROOT)}`
- `{top_days_path.relative_to(PROJECT_ROOT)}`
- `{excess_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
