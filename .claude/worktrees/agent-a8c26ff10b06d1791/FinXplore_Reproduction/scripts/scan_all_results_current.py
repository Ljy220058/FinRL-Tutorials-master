"""Scan current result directories into one compact CSV table."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from scripts.audit_phase30_action_channel import _read_step_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "experiment_logs" / "all_results_current_scan.csv"
TRADING_DAYS = 252


def _run_code(name: str) -> str:
    match = re.match(r"^([0-9]+[a-z]?)_", name)
    return match.group(1) if match else ""


def _wealth_metrics(returns: pd.Series) -> dict[str, float]:
    returns = pd.to_numeric(returns, errors="coerce").fillna(0.0)
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    std = float(returns.std(ddof=1))
    annual_return = float(returns.mean() * TRADING_DAYS)
    annual_volatility = float(std * np.sqrt(TRADING_DAYS))
    sharpe = float((returns.mean() / std) * np.sqrt(TRADING_DAYS)) if std else 0.0
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0
    calmar = float(annual_return / abs(max_drawdown)) if max_drawdown else 0.0
    return {
        "total_return": float(wealth.iloc[-1] - 1.0) if len(wealth) else 0.0,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
    }


def _coerce_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _summarize_result_dir(result_dir: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_code": _run_code(result_dir.name),
        "result_dir": result_dir.name,
        "status": "ok",
        "error": "",
    }
    try:
        frame = _read_step_csv(result_dir)
        returns = pd.to_numeric(frame["portfolio_return"], errors="coerce").fillna(0.0)
        row.update(_wealth_metrics(returns))
        row["rows"] = int(len(frame))
        row["start_date"] = str(pd.to_datetime(frame["date"]).min().date()) if "date" in frame else ""
        row["end_date"] = str(pd.to_datetime(frame["date"]).max().date()) if "date" in frame else ""
        row["accept_rate"] = float(_coerce_bool(frame["accept"]).mean()) if "accept" in frame else np.nan
        if "selected_asset" in frame:
            selected = frame["selected_asset"].astype(str)
            top = selected.value_counts(normalize=True).head(1)
            row["top_selected_asset"] = top.index[0] if not top.empty else ""
            row["top_selected_share"] = float(top.iloc[0]) if not top.empty else np.nan
        else:
            row["top_selected_asset"] = ""
            row["top_selected_share"] = np.nan
        weight_cols = [col for col in frame.columns if col.startswith("portfolio_weight_") and col != "portfolio_weight_sum"]
        if weight_cols:
            weights = frame[weight_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            avg_weights = weights.mean().sort_values(ascending=False)
            row["top_avg_weight_asset"] = avg_weights.index[0].replace("portfolio_weight_", "", 1)
            row["top_avg_weight"] = float(avg_weights.iloc[0])
        else:
            row["top_avg_weight_asset"] = ""
            row["top_avg_weight"] = np.nan
    except Exception as exc:  # noqa: BLE001 - this is a reporting scanner.
        row["status"] = "skipped"
        row["error"] = str(exc)
    return row


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = [_summarize_result_dir(path) for path in sorted(RESULTS_DIR.iterdir()) if path.is_dir() and not path.name.startswith("_")]
    output = pd.DataFrame(rows).sort_values(["run_code", "result_dir"], kind="stable")
    output.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUTPUT_PATH}")
    print(f"rows={len(output)} ok={(output['status'] == 'ok').sum()} skipped={(output['status'] != 'ok').sum()}")


if __name__ == "__main__":
    main()
