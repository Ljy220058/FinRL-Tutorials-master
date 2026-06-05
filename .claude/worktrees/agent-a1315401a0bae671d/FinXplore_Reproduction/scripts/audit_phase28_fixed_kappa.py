"""Audit Phase 2.8 fixed-kappa diagnostic experiments.

This script reads completed result directories for experiments 30-32 and writes
summary artifacts under docs/experiment_logs. It does not retrain models and it
does not modify result directories.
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
EXTENDED_ASSETS = ["QQQ", "XLF", "XLE", "USO", "GLD"]
TRADING_DAYS = 252


@dataclass(frozen=True)
class RunSpec:
    code: str
    label: str
    role: str


RUN_SPECS = [
    RunSpec("30", "FiLM-fixed-kappa", "main_diagnostic"),
    RunSpec("31", "Gated-fixed-kappa", "control"),
    RunSpec("32", "MLP-fixed-kappa", "control"),
]


def _find_run_dir(code: str) -> Path:
    candidates = [path for path in RESULTS_DIR.iterdir() if path.is_dir() and path.name.startswith(f"{code}_")]
    if not candidates:
        raise FileNotFoundError(f"No result directory found for run {code}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_test_csv(run_dir: Path) -> pd.DataFrame:
    candidates: list[tuple[int, int, Path, pd.DataFrame]] = []
    for csv_path in run_dir.iterdir():
        if csv_path.suffix.lower() != ".csv":
            continue
        frame = pd.read_csv(csv_path)
        if "date" not in frame.columns or "portfolio_return" not in frame.columns:
            continue
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        min_year = frame["date"].dropna().min().year if not frame["date"].dropna().empty else 0
        has_test_name = int("测试" in csv_path.name or "test" in csv_path.name.lower())
        looks_like_test_period = int(min_year >= 2022)
        candidates.append((has_test_name, looks_like_test_period, csv_path, frame))
    if not candidates:
        raise FileNotFoundError(f"No step-metric CSV found under {run_dir}")

    candidates.sort(key=lambda item: (item[0], item[1], -len(item[3])), reverse=True)
    return candidates[0][3].sort_values("date").reset_index(drop=True)


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _wealth_and_drawdown(returns: pd.Series) -> tuple[pd.Series, pd.Series, float]:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return wealth, drawdown, float(drawdown.min())


def _annualized_metrics(frame: pd.DataFrame) -> dict[str, float]:
    returns = pd.to_numeric(frame["portfolio_return"], errors="coerce").fillna(0.0)
    wealth, _, max_drawdown = _wealth_and_drawdown(returns)
    std = returns.std(ddof=1)
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_volatility = float(std * np.sqrt(TRADING_DAYS))
    sharpe = float((returns.mean() / std) * np.sqrt(TRADING_DAYS)) if std else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown else 0.0
    return {
        "total_return": float(wealth.iloc[-1] - 1.0),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }


def _selection_summary(frame: pd.DataFrame) -> dict[str, Any]:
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
    }


def _weight_summary(frame: pd.DataFrame) -> dict[str, Any]:
    portfolio_cols = [
        col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"
    ]
    weights = frame[portfolio_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0) if portfolio_cols else pd.DataFrame(index=frame.index)
    extended_cols = [
        f"portfolio_weight_{asset}" for asset in EXTENDED_ASSETS if f"portfolio_weight_{asset}" in weights.columns
    ]
    extended_weight = weights[extended_cols].sum(axis=1) if extended_cols else pd.Series(0.0, index=frame.index)
    hhi = (weights**2).sum(axis=1) if not weights.empty else pd.Series(0.0, index=frame.index)

    selected_weight = []
    for _, row in frame.iterrows():
        asset = str(row.get("selected_asset", ""))
        selected_weight.append(float(row.get(f"portfolio_weight_{asset}", 0.0)))
    selected_weight_series = pd.Series(selected_weight)

    avg_weights = weights.mean().sort_values(ascending=False) if not weights.empty else pd.Series(dtype=float)
    return {
        "avg_ppo_kappa": float(pd.to_numeric(frame.get("ppo_kappa", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).mean()),
        "max_ppo_kappa": float(pd.to_numeric(frame.get("ppo_kappa", pd.Series(0.0, index=frame.index)), errors="coerce").fillna(0.0).max()),
        "avg_extended_weight": float(extended_weight.mean()),
        "max_extended_weight": float(extended_weight.max()),
        "avg_selected_asset_weight": float(selected_weight_series.mean()),
        "max_selected_asset_weight": float(selected_weight_series.max()),
        "avg_hhi": float(hhi.mean()),
        "top_avg_weight_asset": avg_weights.index[0].replace("portfolio_weight_", "") if not avg_weights.empty else "",
        "top_avg_weight": float(avg_weights.iloc[0]) if not avg_weights.empty else 0.0,
    }


def _evidence_summary(frame: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    for col in ["evidence_quality", "selected_confidence", "selected_ticker_relevance", "selected_no_news_mask"]:
        if col not in frame.columns:
            continue
        series = pd.to_numeric(frame[col], errors="coerce")
        result[f"{col}_mean"] = float(series.mean())
        result[f"{col}_accepted_mean"] = float(series[accept].mean()) if accept.any() else float("nan")
        result[f"{col}_rejected_mean"] = float(series[~accept].mean()) if (~accept).any() else float("nan")
    return result


def _asset_distribution(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    selected = frame["selected_asset"].astype(str) if "selected_asset" in frame.columns else pd.Series("", index=frame.index)
    accept = _coerce_bool(frame["accept"]) if "accept" in frame.columns else pd.Series(False, index=frame.index)
    rows = []
    for subset_name, subset in [("selected", selected), ("accepted", selected[accept])]:
        for asset, share in subset.value_counts(normalize=True).items():
            rows.append({"run": label, "subset": subset_name, "asset": asset, "share": float(share)})
    return pd.DataFrame(rows)


def _pct(value: float) -> str:
    return "" if pd.isna(value) else f"{value * 100:.2f}%"


def _fmt(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.4f}"


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    rows = [columns]
    rows.append(["---"] * len(columns))
    for _, row in frame[columns].iterrows():
        rows.append([str(row[col]) for col in columns])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _display_summary(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary.copy()
    pct_cols = [
        "total_return",
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "calmar",
        "acceptance_rate",
        "top_selected_share",
        "top_accepted_share",
        "avg_ppo_kappa",
        "avg_extended_weight",
        "max_extended_weight",
        "avg_selected_asset_weight",
        "max_selected_asset_weight",
        "avg_hhi",
        "top_avg_weight",
        "evidence_quality_mean",
        "selected_no_news_mask_mean",
    ]
    for col in pct_cols:
        if col in display.columns:
            display[col] = display[col].map(_pct)
    for col in ["sharpe"]:
        if col in display.columns:
            display[col] = display[col].map(_fmt)
    return display


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    asset_frames = []

    for spec in RUN_SPECS:
        run_dir = _find_run_dir(spec.code)
        frame = _read_test_csv(run_dir)
        summary_rows.append(
            {
                "run_code": spec.code,
                "run": spec.label,
                "role": spec.role,
                "result_dir": run_dir.name,
                **_annualized_metrics(frame),
                **_selection_summary(frame),
                **_weight_summary(frame),
                **_evidence_summary(frame),
            }
        )
        asset_frames.append(_asset_distribution(frame, spec.label))

    summary = pd.DataFrame(summary_rows)
    asset_distribution = pd.concat(asset_frames, ignore_index=True) if asset_frames else pd.DataFrame()

    summary_path = OUTPUT_DIR / "phase2_8_fixed_kappa_summary.csv"
    asset_path = OUTPUT_DIR / "phase2_8_fixed_kappa_asset_distribution.csv"
    report_path = OUTPUT_DIR / "phase2_8_fixed_kappa_audit.md"

    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    asset_distribution.to_csv(asset_path, index=False, encoding="utf-8-sig")

    display = _display_summary(summary)
    best = summary.sort_values("sharpe", ascending=False).iloc[0]
    film = summary.loc[summary["run"] == "FiLM-fixed-kappa"].iloc[0]
    gated = summary.loc[summary["run"] == "Gated-fixed-kappa"].iloc[0]
    mlp = summary.loc[summary["run"] == "MLP-fixed-kappa"].iloc[0]

    if film["sharpe"] > max(gated["sharpe"], mlp["sharpe"]) and film["avg_extended_weight"] > 0.005:
        verdict = "FiLM 在固定 kappa 诊断中同时满足收益领先和候选资产实际入仓，值得进入多 seed 验证。"
    elif film["avg_extended_weight"] <= 0.005:
        verdict = "FiLM 的候选资产实际权重仍然过低，暂时不能证明候选发现机制有效。"
    else:
        verdict = "FiLM 没有稳定跑赢固定 kappa 对照，应降级为负结果或继续做机制排查。"

    report = f"""# Phase 2.8 Fixed-Kappa 诊断

## 目的

Phase 2.7 发现 `26` 的收益几乎来自 existing 资产集中暴露，而不是 DQN 选择的候选资产。Phase 2.8 固定 `kappa=0.1`，让被接纳的候选资产产生可观测组合权重，用来判断 FiLM 选出来的候选资产是否真的优于 Gated / MLP 对照。

## 总结

{verdict}

本轮 Sharpe 最高的是 `{best['run']}`，Sharpe=`{best['sharpe']:.4f}`，年化收益=`{_pct(best['annual_return'])}`，最大回撤=`{_pct(best['max_drawdown'])}`。

## 指标表

{_markdown_table(display, ['run_code', 'run', 'sharpe', 'annual_return', 'annual_volatility', 'max_drawdown', 'calmar', 'acceptance_rate', 'avg_ppo_kappa', 'avg_extended_weight', 'avg_selected_asset_weight', 'top_selected_asset', 'top_selected_share', 'top_accepted_asset', 'top_accepted_share', 'top_avg_weight_asset', 'top_avg_weight'])}

## 解释规则

- 如果 `30` 同时优于 `31/32`，且 `avg_extended_weight` 明显非零，说明 FiLM 的候选资产选择有诊断价值。
- 如果 `30` 收益高但 `avg_extended_weight` 仍接近 0，说明收益仍可能来自 PPO existing 侧，不应声称候选发现有效。
- 如果 `31/32` 优于 `30`，说明 FiLM 结构没有比简单 coverage gate 或参数匹配 MLP 提供额外贡献。

## 生成文件

- `{summary_path.relative_to(PROJECT_ROOT)}`
- `{asset_path.relative_to(PROJECT_ROOT)}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
