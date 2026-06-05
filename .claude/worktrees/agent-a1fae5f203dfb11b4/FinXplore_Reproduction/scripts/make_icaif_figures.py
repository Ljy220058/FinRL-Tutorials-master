"""Generate Nature-style ICAIF manuscript figures from FinXplore artifacts.

The script is intentionally separate from training. It reads existing metrics and
LLM score panels, then exports publication figures plus source-data CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finxplore.result_naming import find_metrics_file


PALETTE = {
    "no_llm": "#4B5563",
    "structured": "#0F4D92",
    "baseline": "#9CA3AF",
    "equal_weight": "#767676",
    "winner": "#42949E",
    "loser": "#B64342",
    "mvo": "#9A4D8E",
    "positive": "#2E9E44",
    "negative": "#B64342",
    "neutral": "#D8D8D8",
    "accent": "#E28E2C",
    "text": "#272727",
}


def apply_nature_style() -> None:
    """Apply compact Nature-style plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.labelsize": 7,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 6,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.transparent": False,
        }
    )


def mm_to_inches(width_mm: float, height_mm: float) -> tuple[float, float]:
    return width_mm / 25.4, height_mm / 25.4


def add_panel_label(ax, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=PALETTE["text"],
    )


def save_figure(fig, output_dir: Path, stem: str, dpi: int = 600) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.tiff", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_metrics(results_dir: Path, split: str) -> pd.DataFrame | None:
    path = find_metrics_file(results_dir, split)
    if path is None:
        return None
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    else:
        df["date"] = pd.RangeIndex(len(df))
    df["portfolio_return"] = pd.to_numeric(df["portfolio_return"], errors="coerce").fillna(0.0)
    df["delta_sr"] = pd.to_numeric(df.get("delta_sr", 0.0), errors="coerce").fillna(0.0)
    if "accept" in df.columns:
        df["accept"] = df["accept"].astype(bool)
    else:
        df["accept"] = df["delta_sr"] > 0
    return df


def compound_returns(returns: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(returns), dtype=float)
    return np.cumprod(1.0 + values) - 1.0


def compute_metrics(returns: pd.Series) -> dict[str, float]:
    returns = pd.to_numeric(returns, errors="coerce").fillna(0.0).astype(float)
    compounded = compound_returns(returns)
    running_max = np.maximum.accumulate(1.0 + compounded)
    drawdown = (1.0 + compounded) / running_max - 1.0
    annual_return = (1.0 + compounded[-1]) ** (252.0 / max(len(returns), 1)) - 1.0 if len(returns) else 0.0
    annual_vol = float(returns.std(ddof=0) * np.sqrt(252))
    sharpe = float(returns.mean() / (returns.std(ddof=0) + 1e-12) * np.sqrt(252))
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0
    calmar = float(annual_return / (abs(max_drawdown) + 1e-12))
    return {
        "Annual return": float(annual_return),
        "Sharpe": sharpe,
        "Max drawdown": max_drawdown,
        "Calmar": calmar,
        "Annual volatility": annual_vol,
    }


def make_performance_figure(no_llm: pd.DataFrame | None, structured: pd.DataFrame | None, output_dir: Path, split: str) -> bool:
    if no_llm is None and structured is None:
        return False

    source_rows = []
    fig, axes = plt.subplots(1, 2, figsize=mm_to_inches(183, 78), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax_curve, ax_bar = axes

    series = []
    if no_llm is not None:
        series.append(("No LLM", no_llm, PALETTE["no_llm"]))
    if structured is not None:
        series.append(("Structured LLM", structured, PALETTE["structured"]))

    for label, df, color in series:
        curve = compound_returns(df["portfolio_return"])
        ax_curve.plot(df["date"], curve * 100.0, label=label, color=color, linewidth=1.4)
        for date, value in zip(df["date"], curve):
            source_rows.append({"panel": "a", "method": label, "date": date, "compound_return": value})

    add_panel_label(ax_curve, "a")
    ax_curve.set_title("Out-of-sample cumulative return")
    ax_curve.set_ylabel("Compound return (%)")
    ax_curve.set_xlabel("")
    ax_curve.legend(loc="best")
    if not isinstance(series[0][1]["date"].iloc[0], (int, np.integer)):
        ax_curve.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax_curve.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
        fig.autofmt_xdate(rotation=30, ha="right")

    metric_order = ["Sharpe", "Annual return", "Max drawdown", "Calmar"]
    metric_table = []
    for label, df, _ in series:
        metrics = compute_metrics(df["portfolio_return"])
        for metric in metric_order:
            metric_table.append({"method": label, "metric": metric, "value": metrics[metric]})
            source_rows.append({"panel": "b", "method": label, "metric": metric, "value": metrics[metric]})
    metric_df = pd.DataFrame(metric_table)
    pivot = metric_df.pivot(index="metric", columns="method", values="value").reindex(metric_order)
    x = np.arange(len(metric_order))
    width = 0.34
    for idx, (label, _, color) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * width
        values = pivot[label].values
        display_values = values.copy()
        display_values[metric_order.index("Annual return")] *= 100.0
        display_values[metric_order.index("Max drawdown")] *= 100.0
        ax_bar.bar(x + offset, display_values, width=width, label=label, color=color, alpha=0.92)

    add_panel_label(ax_bar, "b")
    ax_bar.axhline(0, color="#A8A8A8", linewidth=0.6)
    ax_bar.set_title("Summary metrics")
    ax_bar.set_ylabel("Value; returns and drawdown in %")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Sharpe", "Ann. return", "Max DD", "Calmar"], rotation=25, ha="right")

    fig.suptitle("Structured news-impact states are evaluated on the same market panel", x=0.02, ha="left", y=1.03, fontsize=7)
    fig.tight_layout()
    pd.DataFrame(source_rows).to_csv(output_dir / f"figure_1_performance_{split}_source.csv", index=False)
    save_figure(fig, output_dir, f"figure_1_performance_{split}")
    return True


def make_llm_state_audit(panel_path: Path, output_dir: Path) -> bool:
    if not panel_path.exists():
        return False
    panel = pd.read_csv(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    for column in ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask", "impact_direction"]:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    news_days = panel[panel["no_news_mask"] == 0].copy()
    coverage = (1.0 - panel.groupby("tic")["no_news_mask"].mean()).sort_values(ascending=True)
    annual = news_days.groupby(news_days["date"].dt.year).size()
    direction_counts = news_days["impact_direction"].value_counts().sort_index()

    fig = plt.figure(figsize=mm_to_inches(183, 125))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.34)
    ax_cov = fig.add_subplot(grid[:, 0])
    ax_score = fig.add_subplot(grid[0, 1])
    ax_rel = fig.add_subplot(grid[1, 1])

    colors = [PALETTE["structured"] if v >= coverage.median() else PALETTE["baseline"] for v in coverage.values]
    ax_cov.barh(coverage.index, coverage.values * 100.0, color=colors, height=0.72)
    add_panel_label(ax_cov, "a")
    ax_cov.set_title("Ticker-level news coverage")
    ax_cov.set_xlabel("Ticker-days with scored news (%)")
    ax_cov.set_ylabel("")
    ax_cov.set_xlim(0, 100)

    bins = np.linspace(-1, 1, 41)
    ax_score.hist(news_days["news_impact_score"], bins=bins, color=PALETTE["structured"], alpha=0.86, edgecolor="white", linewidth=0.25)
    ax_score.axvline(0, color=PALETTE["text"], linewidth=0.7)
    add_panel_label(ax_score, "b")
    ax_score.set_title("LLM news-impact score")
    ax_score.set_xlabel("Score")
    ax_score.set_ylabel("Ticker-days")

    sample = news_days.sample(n=min(5000, len(news_days)), random_state=42) if len(news_days) else news_days
    ax_rel.scatter(
        sample["ticker_relevance"],
        sample["confidence"],
        c=sample["news_impact_score"],
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        s=5,
        alpha=0.25,
        linewidths=0,
    )
    add_panel_label(ax_rel, "c")
    ax_rel.set_title("Scoring certainty and ticker relevance")
    ax_rel.set_xlabel("Ticker relevance")
    ax_rel.set_ylabel("Confidence")
    ax_rel.set_xlim(-0.02, 1.02)
    ax_rel.set_ylim(-0.02, 1.02)

    source = pd.concat(
        [
            coverage.rename("coverage_rate").reset_index().assign(panel="a"),
            pd.DataFrame({"impact_direction": direction_counts.index, "count": direction_counts.values, "panel": "b_direction_counts"}),
            annual.rename("news_ticker_days").reset_index().rename(columns={"date": "year"}).assign(panel="annual"),
            sample[["date", "tic", "news_impact_score", "confidence", "ticker_relevance"]].assign(panel="c"),
        ],
        ignore_index=True,
        sort=False,
    )
    source.to_csv(output_dir / "figure_2_llm_state_audit_source.csv", index=False)
    fig.suptitle("LLM scoring panel is dense enough for ticker-date state augmentation", x=0.02, ha="left", y=0.995, fontsize=7)
    save_figure(fig, output_dir, "figure_2_llm_state_audit")
    return True


def make_delta_diagnostics(no_llm: pd.DataFrame | None, structured: pd.DataFrame | None, output_dir: Path, split: str) -> bool:
    if no_llm is None and structured is None:
        return False
    fig, axes = plt.subplots(1, 2, figsize=mm_to_inches(183, 74))
    ax_hist, ax_accept = axes
    source_rows = []
    series = []
    if no_llm is not None:
        series.append(("No LLM", no_llm, PALETTE["no_llm"]))
    if structured is not None:
        series.append(("Structured LLM", structured, PALETTE["structured"]))

    bins = np.linspace(
        min(float(df["delta_sr"].min()) for _, df, _ in series),
        max(float(df["delta_sr"].max()) for _, df, _ in series),
        45,
    )
    for label, df, color in series:
        ax_hist.hist(df["delta_sr"], bins=bins, density=True, histtype="step", linewidth=1.25, label=label, color=color)
        for value in df["delta_sr"]:
            source_rows.append({"panel": "a", "method": label, "delta_sr": value})
    ax_hist.axvline(0, color=PALETTE["text"], linewidth=0.7, linestyle="--")
    add_panel_label(ax_hist, "a")
    ax_hist.set_title("Opportunity-discovery reward distribution")
    ax_hist.set_xlabel("Delta Sharpe")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(loc="best")

    accept_values = [df["accept"].mean() * 100.0 for _, df, _ in series]
    ax_accept.bar([label for label, _, _ in series], accept_values, color=[color for _, _, color in series], width=0.62)
    for label, value in zip([label for label, _, _ in series], accept_values):
        source_rows.append({"panel": "b", "method": label, "acceptance_rate": value / 100.0})
    add_panel_label(ax_accept, "b")
    ax_accept.set_title("Candidate acceptance rate")
    ax_accept.set_ylabel("Accepted candidates (%)")
    ax_accept.set_ylim(0, max(60, max(accept_values) * 1.2 if accept_values else 60))

    pd.DataFrame(source_rows).to_csv(output_dir / f"figure_3_delta_diagnostics_{split}_source.csv", index=False)
    fig.suptitle("Exploration diagnostics separate opportunity quality from portfolio returns", x=0.02, ha="left", y=1.03, fontsize=7)
    fig.tight_layout()
    save_figure(fig, output_dir, f"figure_3_delta_diagnostics_{split}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Nature-style ICAIF figures from FinXplore outputs.")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--no-llm-results", default="results/05_新闻覆盖基线_不使用大语言模型")
    parser.add_argument("--structured-results", default="results/07_新闻覆盖对照_结构化大语言模型旧接入")
    parser.add_argument("--llm-panel", default="data/processed/news_covered_18_5/llm_scores_panel_18_5.csv")
    parser.add_argument("--output-dir", default="figures/icaif")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_nature_style()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    no_llm = load_metrics(Path(args.no_llm_results), args.split)
    structured = load_metrics(Path(args.structured_results), args.split)
    generated = {
        "performance": make_performance_figure(no_llm, structured, output_dir, args.split),
        "llm_state_audit": make_llm_state_audit(Path(args.llm_panel), output_dir),
        "delta_diagnostics": make_delta_diagnostics(no_llm, structured, output_dir, args.split),
    }
    summary = pd.DataFrame([{"figure": key, "generated": value} for key, value in generated.items()])
    summary.to_csv(output_dir / f"figure_generation_summary_{args.split}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
