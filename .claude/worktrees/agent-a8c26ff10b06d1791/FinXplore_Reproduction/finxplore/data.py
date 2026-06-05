"""FinXplore 数据下载、特征工程、缓存与 LLM 情绪合并。

本模块是实验的数据入口：先准备 existing/extended 两个资产宇宙的行情，
再补技术指标和收益率，最后按配置选择是否合并 LLM 情绪分数。

阅读本文件时建议抓住三条线：
1. 市场数据线：YahooDownloader 下载 OHLCV，``pct_change`` 表示日收益。
2. 特征工程线：FinRL FeatureEngineer 添加 MACD、RSI、CCI 等技术指标。
3. LLM 扩展线：情绪分数只在 ``llm.enabled=true`` 时进入数据表，严格复现配置不会使用。
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib import request as urllib_request

import numpy as np
import pandas as pd

from finrl.meta.preprocessor.preprocessors import FeatureEngineer
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader

from .config import PROJECT_ROOT


TECHNICAL_INDICATORS = [
    "macd",
    "boll_ub",
    "boll_lb",
    "rsi_30",
    "cci_30",
    "dx_30",
    "close_30_sma",
    "close_60_sma",
]


def add_coverage_event_features(
    df: pd.DataFrame,
    *,
    impact_col: str = "news_impact_score",
    confidence_col: str = "confidence",
    relevance_col: str = "ticker_relevance",
    no_news_col: str = "no_news_mask",
    min_confidence: float = 0.5,
    min_relevance: float = 0.5,
) -> pd.DataFrame:
    """Add deterministic coverage-aware event features without using future returns."""
    frame = df.copy()
    defaults = {
        impact_col: 0.0,
        confidence_col: 0.0,
        relevance_col: 0.0,
        no_news_col: 1.0,
    }
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(default)

    confidence = frame[confidence_col].clip(0.0, 1.0)
    relevance = frame[relevance_col].clip(0.0, 1.0)
    no_news = frame[no_news_col].clip(0.0, 1.0)
    evidence_quality = (1.0 - no_news) * confidence * relevance
    frame["evidence_quality"] = evidence_quality
    frame["effective_news_impact"] = pd.to_numeric(frame[impact_col], errors="coerce").fillna(0.0) * evidence_quality

    if "days_since_last_news" not in frame.columns:
        frame["days_since_last_news"] = _compute_days_since_last_news(frame, no_news_col=no_news_col)
    else:
        frame["days_since_last_news"] = pd.to_numeric(frame["days_since_last_news"], errors="coerce")
        fallback_days = _compute_days_since_last_news(frame, no_news_col=no_news_col)
        frame["days_since_last_news"] = frame["days_since_last_news"].fillna(pd.Series(fallback_days, index=frame.index))

    pattern = np.zeros(len(frame), dtype=np.int64)
    pattern[confidence.to_numpy() < float(min_confidence)] = 1
    pattern[relevance.to_numpy() < float(min_relevance)] = 2
    pattern[no_news.to_numpy() >= 0.5] = 3
    frame["missing_pattern_id"] = pattern
    frame["confidence_bin"] = _quality_bin(confidence)
    frame["relevance_bin"] = _quality_bin(relevance)
    frame["days_since_last_news_bin"] = _days_since_bin(frame["days_since_last_news"])
    return frame


def _compute_days_since_last_news(df: pd.DataFrame, *, no_news_col: str = "no_news_mask") -> np.ndarray:
    """Count prior no-news streak per ticker without looking ahead."""
    no_news = pd.to_numeric(df[no_news_col], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    if "date" not in df.columns or "tic" not in df.columns:
        return np.where(no_news.to_numpy() >= 0.5, 1, 0).astype(np.int64)

    ordered = df.assign(
        _original_order=np.arange(len(df)),
        _date_for_coverage=pd.to_datetime(df["date"], errors="coerce"),
        _no_news_for_coverage=no_news,
    ).sort_values(["tic", "_date_for_coverage", "_original_order"])
    days = np.zeros(len(df), dtype=np.int64)
    for _, group in ordered.groupby("tic", sort=False):
        streak = 0
        for original_order, current_no_news_value in group[["_original_order", "_no_news_for_coverage"]].itertuples(index=False, name=None):
            original_order = int(original_order)
            current_no_news = float(current_no_news_value) >= 0.5
            if current_no_news:
                streak += 1
                days[original_order] = streak
            else:
                streak = 0
                days[original_order] = 0
    return days


def _quality_bin(values: pd.Series) -> np.ndarray:
    """Map confidence/relevance into low=0, medium=1, high=2."""
    numeric = pd.to_numeric(values, errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy()
    return np.select([numeric < 0.4, numeric < 0.7], [0, 1], default=2).astype(np.int64)


def _days_since_bin(values: pd.Series) -> np.ndarray:
    """Map days since last news into 0, 1-3, 4-10, and >10 bins."""
    numeric = pd.to_numeric(values, errors="coerce").fillna(11).clip(lower=0).to_numpy()
    return np.select([numeric == 0, numeric <= 3, numeric <= 10], [0, 1, 2], default=3).astype(np.int64)


class FinXploreDataLoader:
    """负责把 YAML 配置转成可训练的数据表。

    输出的两个 DataFrame 必须至少包含 ``date``、``tic``、``close``、
    ``pct_change`` 和技术指标列；环境会直接依赖这些列构造状态。

    数据处理结果会写到 ``data/processed``。后续训练优先读取缓存，
    因此如果你修改股票池、日期、技术指标或 LLM 情绪路径，要关注缓存签名是否更新。
    """

    def __init__(self, config: dict[str, Any], project_root: Path | None = None):
        """把配置字典拆成数据处理会用到的成员变量。

        这个初始化函数不下载数据，只保存参数。真正的数据下载和缓存判断在
        ``fetch_and_process_data`` 里发生。
        """
        self.config = config
        self.project_root = project_root or PROJECT_ROOT
        # 日期和股票池完全由配置控制，方便做论文复现与消融实验。
        self.start_date = config["env"]["start_date"]
        self.end_date = config["env"]["end_date"]
        self.existing_tickers = config["universe"]["existing"]
        self.extended_tickers = config["universe"]["extended"]
        self.tech_indicator_list = list(TECHNICAL_INDICATORS)

        llm_cfg = config.get("llm", {})
        # LLM 默认关闭；打开后，情绪分数会作为额外状态/奖励偏置进入环境。
        self.llm_enabled = bool(llm_cfg.get("enabled", False))
        self.llm_sentiment_col = llm_cfg.get("sentiment_col", "llm_sentiment")
        self.llm_state_cols = list(llm_cfg.get("state_cols", []))
        self.llm_neutral_level = float(llm_cfg.get("neutral_level", 3.0))
        # policy_sentiment_path 是离线情绪 CSV 路径；这是推荐的可复现实验方式。
        self.llm_policy_sentiment_path = llm_cfg.get("policy_sentiment_path")
        # 下面这些在线 LLM 参数只在 enable_online_sentiment=True 时才会真的使用。
        self.llm_provider = llm_cfg.get("provider", "deepseek")
        self.llm_model = llm_cfg.get("model", "deepseek-chat")
        self.llm_api_base = llm_cfg.get("api_base", "https://api.deepseek.com")
        self.llm_api_key_env = llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        self.llm_enable_online_sentiment = bool(llm_cfg.get("enable_online_sentiment", False))
        self.llm_policy_text_path = llm_cfg.get("policy_text_path", "")
        self.llm_request_timeout_sec = int(llm_cfg.get("request_timeout_sec", 30))
        self.llm_retry_count = int(llm_cfg.get("retry_count", 2))
        self.llm_sleep_ms = int(llm_cfg.get("sleep_ms_between_calls", 80))

    def fetch_and_process_data(self, save_dir: str | Path = "data/processed") -> tuple[pd.DataFrame, pd.DataFrame]:
        """返回处理后的 existing/extended 数据，优先复用本地缓存。

        缓存能避免每次训练都重新下载 Yahoo 数据，也能保证同一配置下结果更稳定。
        如果缓存签名与当前配置不一致，会自动重新构建。

        返回：
        - existing_df：PPO 管理的已有资产池数据。
        - extended_df：DQN 探索的候选资产池数据。
        两个表后面会被 DualUniverseDataset 对齐到共同交易日期。
        """
        save_dir = Path(save_dir)
        if not save_dir.is_absolute():
            save_dir = self.project_root / save_dir
        save_dir.mkdir(parents=True, exist_ok=True)

        existing_path = save_dir / "existing_universe.csv"
        extended_path = save_dir / "extended_universe.csv"
        signature_path = save_dir / "cache_signature.json"
        # expected_signature 记录“当前配置希望看到什么数据”，用来和缓存签名对比。
        expected_signature = self._build_cache_signature()

        # 快路径：已有 CSV 且列、股票池、日期范围和 LLM 配置都匹配时直接读取。
        # 这一步很重要：完整论文配置时间跨度长，反复下载会慢且容易受网络影响。
        if existing_path.exists() and extended_path.exists():
            existing_df = pd.read_csv(existing_path)
            extended_df = pd.read_csv(extended_path)
            existing_df.columns = existing_df.columns.str.strip()
            extended_df.columns = extended_df.columns.str.strip()
            if self._cache_matches_config(existing_df, extended_df, signature_path, expected_signature):
                # 即使缓存文件里有更多 ticker，也只保留当前配置需要的股票。
                existing_df = existing_df[existing_df["tic"].isin(self.existing_tickers)].reset_index(drop=True)
                extended_df = extended_df[extended_df["tic"].isin(self.extended_tickers)].reset_index(drop=True)
                if self.llm_enabled:
                    # LLM 情绪可以在读取缓存后再合并，方便替换离线情绪文件。
                    existing_df = self._merge_llm_policy_sentiment(existing_df)
                    extended_df = self._merge_llm_policy_sentiment(extended_df)
                return existing_df, extended_df

        # 慢路径：下载行情 -> 添加技术指标 -> 准备/合并 LLM 情绪 -> 写入缓存。
        # 如果你发现训练数据不符合预期，通常先检查这里生成的两个 CSV。
        existing_df = self._download_and_clean(self.existing_tickers, "existing")
        extended_df = self._download_and_clean(self.extended_tickers, "extended")
        # 两个资产宇宙必须拥有完全一致的交易日期，否则环境无法同一天比较收益。
        existing_df, extended_df = self._align_to_common_trading_window(existing_df, extended_df)
        existing_df = self._add_features(existing_df)
        extended_df = self._add_features(extended_df)
        self._ensure_llm_policy_sentiment(existing_df, extended_df, save_dir)
        existing_df = self._merge_llm_policy_sentiment(existing_df)
        extended_df = self._merge_llm_policy_sentiment(extended_df)
        # 矩形面板保证每个日期都有每个 ticker，一旦缺失就提前报错。
        self._assert_rectangular_panel(existing_df, self.existing_tickers, "existing")
        self._assert_rectangular_panel(extended_df, self.extended_tickers, "extended")

        for name, frame in [("existing", existing_df), ("extended", extended_df)]:
            if "tic" not in frame.columns:
                raise ValueError(f"Processed {name} dataset missing required column: tic")

        existing_df.to_csv(existing_path, index=False)
        extended_df.to_csv(extended_path, index=False)
        # 写入签名，下次运行时可以判断缓存是否仍对应当前配置。
        signature_path.write_text(json.dumps(expected_signature, ensure_ascii=False, indent=2), encoding="utf-8")
        return existing_df, extended_df

    def _download_and_clean(self, tickers: list[str], name: str) -> pd.DataFrame:
        """从 Yahoo Finance 下载行情，并计算逐 ticker 日收益率。

        ``pct_change`` 是后续环境计算组合收益的基础字段。这里按 ticker 分组计算，
        避免不同股票之间首尾相接造成错误收益。
        """
        print(f"Downloading {name} universe: {tickers}")
        import yfinance as yf

        cache_dir = self.project_root / "custom_cache_dir"
        cache_dir.mkdir(exist_ok=True)
        yf.set_tz_cache_location(str(cache_dir))

        system_cfg = self.config.get("system", {})
        # 国内网络环境下可能需要代理；配置关闭时不会改动系统代理。
        if bool(system_cfg.get("use_proxy", False)):
            port = int(system_cfg.get("http_proxy_port", 7890))
            url = system_cfg.get("proxy", f"http://127.0.0.1:{port}")
            yf.set_config(proxy={"http": url, "https": url})
            os.environ["HTTP_PROXY"] = url
            os.environ["HTTPS_PROXY"] = url

        market_data_source = str(system_cfg.get("market_data_source", "auto")).strip().lower()
        allowed_sources = {"auto", "yahoo", "nasdaq"}
        if market_data_source not in allowed_sources:
            raise ValueError(
                f"Unsupported system.market_data_source={market_data_source!r}; "
                f"expected one of {sorted(allowed_sources)}"
            )

        if market_data_source == "nasdaq":
            # 强制使用 Nasdaq API，适合 Yahoo 下载长期失败时手动指定。
            df = self._download_from_nasdaq_api(tickers, name)
        else:
            try:
                df = YahooDownloader(
                    start_date=self.start_date,
                    end_date=self.end_date,
                    ticker_list=tickers,
                ).fetch_data()
            except Exception as error:
                if market_data_source == "yahoo":
                    # 如果用户明确指定 yahoo，就把 Yahoo 错误抛出，便于定位数据源问题。
                    raise
                # auto 模式下 Yahoo 失败会自动尝试 Nasdaq，提升可运行性。
                print(f"Yahoo download failed for {name}; falling back to Nasdaq API. Reason: {error}")
                df = self._download_from_nasdaq_api(tickers, name)
        if df.empty or "tic" not in df.columns:
            if market_data_source == "yahoo":
                raise ValueError(f"{name} Yahoo download returned no usable ticker data.")
            df = self._download_from_nasdaq_api(tickers, name)
        df["tic"] = df["tic"].astype(str).str.strip()
        missing_after_yahoo = self._missing_configured_tickers(df, tickers)
        if missing_after_yahoo and market_data_source != "yahoo":
            # Yahoo 有时只漏掉个别 ticker；这里只对缺失 ticker 做 Nasdaq 补齐。
            fallback_df = self._download_from_nasdaq_api(missing_after_yahoo, name)
            df = pd.concat([df, fallback_df], ignore_index=True)
        self._assert_ticker_coverage(df, tickers, name)
        df["pct_change"] = df.groupby("tic")["close"].pct_change()
        df = df.dropna(subset=["pct_change"]).reset_index(drop=True)
        self._assert_ticker_coverage(df, tickers, name)
        return df

    def _missing_configured_tickers(self, df: pd.DataFrame, expected_tickers: list[str]) -> list[str]:
        """找出下载结果里缺失的配置 ticker。"""
        if "tic" not in df.columns:
            return list(expected_tickers)
        actual = set(df["tic"].astype(str).str.strip().unique())
        return [ticker for ticker in expected_tickers if ticker not in actual]

    def _download_from_nasdaq_api(self, tickers: list[str], name: str) -> pd.DataFrame:
        """使用 Nasdaq historical API 下载行情，作为 Yahoo 的兜底数据源。"""
        frames = []
        for ticker in tickers:
            # extended 通常是 ETF/商品类资产，Nasdaq API 需要 assetclass=etf。
            assetclass = "etf" if name == "extended" else "stocks"
            url = (
                f"https://api.nasdaq.com/api/quote/{ticker}/historical"
                f"?assetclass={assetclass}&fromdate={self.start_date}&todate={self.end_date}&limit=9999"
            )
            request = urllib_request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                    "Accept": "application/json, text/plain, */*",
                    "Origin": "https://www.nasdaq.com",
                    "Referer": "https://www.nasdaq.com/",
                },
            )
            last_error = None
            for attempt in range(3):
                try:
                    with urllib_request.urlopen(request, timeout=self.llm_request_timeout_sec) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    break
                except Exception as error:
                    last_error = error
                    if attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise ValueError(f"Nasdaq fallback failed for {ticker}: {last_error}") from error

            rows = payload.get("data", {}).get("tradesTable", {}).get("rows", [])
            if not rows:
                raise ValueError(f"Nasdaq fallback returned no rows for {ticker}")
            frames.append(self._standardize_nasdaq_rows(rows, ticker))
            # 简单限速，避免连续请求过快。
            time.sleep(0.2)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _standardize_nasdaq_rows(self, rows: list[dict[str, Any]], ticker: str) -> pd.DataFrame:
        """把 Nasdaq 返回的字符串行情转成项目统一格式。"""
        frame = pd.DataFrame(rows)
        required = {"date", "open", "high", "low", "close", "volume"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Nasdaq rows for {ticker} missing columns: {sorted(missing)}")

        def parse_number(value: object) -> float:
            """解析 Nasdaq 的 '$192.53' 或 '42,672,150' 这种字符串数字。"""
            text = str(value).replace("$", "").replace(",", "").strip()
            if text.upper() in {"N/A", "NA", "--", ""}:
                return np.nan
            return float(text)

        normalized = pd.DataFrame(
            {
                "date": pd.to_datetime(frame["date"], errors="coerce"),
                "tic": ticker,
                "open": frame["open"].map(parse_number),
                "high": frame["high"].map(parse_number),
                "low": frame["low"].map(parse_number),
                "close": frame["close"].map(parse_number),
                "volume": frame["volume"].map(parse_number),
            }
        )
        normalized = normalized.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
        # day 是 FinRL 常用字段，表示星期几；后续特征工程可能依赖它。
        normalized["day"] = normalized["date"].dt.dayofweek
        normalized["date"] = normalized["date"].dt.strftime("%Y-%m-%d")
        return normalized.sort_values(["date", "tic"]).reset_index(drop=True)

    def _normalize_market_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """统一日期格式和 ticker 字符串格式。"""
        normalized = df.copy()
        normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        normalized = normalized.dropna(subset=["date", "tic"]).copy()
        normalized["tic"] = normalized["tic"].astype(str).str.strip()
        return normalized

    def _assert_ticker_coverage(self, df: pd.DataFrame, expected_tickers: list[str], name: str) -> None:
        """确保下载结果覆盖配置里要求的全部 ticker。"""
        if "tic" not in df.columns:
            raise ValueError(f"{name} data missing required column: tic")
        actual = set(df["tic"].astype(str).str.strip().unique())
        missing = sorted(set(expected_tickers) - actual)
        if missing:
            raise ValueError(f"{name} data missing configured tickers: {missing}")

    def _align_to_common_trading_window(
        self,
        existing_df: pd.DataFrame,
        extended_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """把 existing/extended 对齐到所有 ticker 共同拥有的交易日。

        这一步牺牲一部分起始日期，但能避免某个 ticker 上市较晚导致面板缺口。
        对强化学习环境来说，完整矩形面板比多保留几天数据更重要。
        """
        existing_df = self._normalize_market_dates(existing_df)
        extended_df = self._normalize_market_dates(extended_df)
        self._assert_ticker_coverage(existing_df, self.existing_tickers, "existing")
        self._assert_ticker_coverage(extended_df, self.extended_tickers, "extended")

        date_sets = []
        for frame in (existing_df, extended_df):
            for tic in sorted(frame["tic"].unique()):
                tic_dates = set(frame.loc[frame["tic"] == tic, "date"])
                if not tic_dates:
                    raise ValueError(f"No market dates found for ticker: {tic}")
                date_sets.append(tic_dates)
        # 取所有 ticker 日期集合的交集，保证每个交易日都有完整资产截面。
        common_dates = sorted(set.intersection(*date_sets)) if date_sets else []
        if not common_dates:
            raise ValueError("No common trading dates across configured existing and extended tickers.")

        existing_aligned = existing_df[existing_df["date"].isin(common_dates)].copy()
        extended_aligned = extended_df[extended_df["date"].isin(common_dates)].copy()
        existing_aligned = existing_aligned.sort_values(["date", "tic"]).reset_index(drop=True)
        extended_aligned = extended_aligned.sort_values(["date", "tic"]).reset_index(drop=True)
        self._assert_rectangular_panel(existing_aligned, self.existing_tickers, "existing")
        self._assert_rectangular_panel(extended_aligned, self.extended_tickers, "extended")
        return existing_aligned, extended_aligned

    def _assert_rectangular_panel(self, df: pd.DataFrame, expected_tickers: list[str], name: str) -> None:
        """检查数据是否是“日期 x ticker”的完整矩形面板。"""
        self._assert_ticker_coverage(df, expected_tickers, name)
        duplicate_count = int(df.duplicated(["date", "tic"]).sum())
        if duplicate_count:
            raise ValueError(f"{name} data contains duplicate (date, tic) rows: {duplicate_count}")

        expected_set = set(expected_tickers)
        actual_set = set(df["tic"].astype(str).str.strip().unique())
        extra = sorted(actual_set - expected_set)
        if extra:
            raise ValueError(f"{name} data contains unexpected tickers: {extra}")

        counts = df.groupby("tic")["date"].nunique()
        if counts.nunique() != 1:
            raise ValueError(f"{name} data is not rectangular by ticker: {counts.to_dict()}")

        # 不仅数量要相等，具体日期集合也必须一致。
        expected_dates = set(df[df["tic"] == expected_tickers[0]]["date"])
        for tic in expected_tickers[1:]:
            tic_dates = set(df[df["tic"] == tic]["date"])
            if tic_dates != expected_dates:
                raise ValueError(f"{name} data ticker {tic} does not share the common trading calendar")

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """调用 FinRL FeatureEngineer 添加论文复现所需的技术指标。

        这些指标会进入 PPO 状态，让策略不仅看到价格收益，还能看到趋势、动量、
        超买超卖等常见技术分析信号。
        """
        engineer = FeatureEngineer(
            use_technical_indicator=True,
            tech_indicator_list=self.tech_indicator_list,
            use_vix=False,
            use_turbulence=False,
            user_defined_feature=False,
        )
        # 使用 add_technical_indicator 而不是 preprocess_data，是为了避免 FinRL 清洗步骤
        # 丢掉历史不完整但已经通过共同交易日对齐的 ticker。
        processed_df = engineer.add_technical_indicator(df.copy())
        processed_df.columns = processed_df.columns.str.strip()
        # 不同版本 FinRL 可能把 ticker 列命名成 symbol/ticker，这里统一为 tic。
        if "tic" not in processed_df.columns:
            candidates = [c for c in processed_df.columns if str(c).lower().strip() in ("symbol", "ticker")]
            if candidates:
                processed_df = processed_df.rename(columns={candidates[0]: "tic"})
            elif "tic" in df.columns:
                processed_df = processed_df.merge(
                    df[["date", "close", "tic"]].drop_duplicates(),
                    on=["date", "close"],
                    how="left",
                )
        processed_df = processed_df.sort_values(["tic", "date"]).reset_index(drop=True)
        fill_cols = [c for c in processed_df.columns if c not in ["tic", "date"]]
        if fill_cols:
            # 技术指标窗口前几天可能为空；这里只允许用历史值前向填充，避免 bfill 偷看未来。
            processed_df[fill_cols] = processed_df.groupby("tic")[fill_cols].transform(lambda frame: frame.ffill())
            leading_fill_cols = [c for c in fill_cols if c in [*self.tech_indicator_list, "pct_change"]]
            if leading_fill_cols:
                # 窗口起点仍缺失的技术指标/收益用中性 0 占位，保留矩形面板但不引入未来值。
                processed_df[leading_fill_cols] = processed_df[leading_fill_cols].fillna(0.0)
        required_cols = ["date", "tic", "close", "pct_change", *self.tech_indicator_list]
        return processed_df.dropna(subset=required_cols).reset_index(drop=True)

    def _build_cache_signature(self) -> dict[str, Any]:
        """生成缓存签名，用来判断 CSV 是否对应当前实验配置。

        设计意图：同一个 CSV 不能混用于不同股票池、不同日期范围或不同 LLM 设置。
        否则训练结果看似能跑，其实已经不是当前 YAML 配置描述的实验。
        """
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "existing_tickers": sorted(self.existing_tickers),
            "extended_tickers": sorted(self.extended_tickers),
            "tech_indicator_list": self.tech_indicator_list,
            "llm_enabled": self.llm_enabled,
            "llm_sentiment_col": self.llm_sentiment_col,
            "llm_state_cols": self.llm_state_cols,
            "llm_policy_sentiment_path": self.llm_policy_sentiment_path,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_enable_online_sentiment": self.llm_enable_online_sentiment,
            "llm_policy_text_path": self.llm_policy_text_path,
        }

    def _cache_matches_config(
        self,
        existing_df: pd.DataFrame,
        extended_df: pd.DataFrame,
        signature_path: Path,
        expected_signature: dict[str, Any],
    ) -> bool:
        """检查缓存是否可以安全复用。"""
        required = ["tic", "date", "close", "pct_change", *self.tech_indicator_list]
        if any(col not in existing_df.columns or col not in extended_df.columns for col in required):
            return False
        if self.llm_enabled and not self.llm_policy_sentiment_path and (
            self.llm_sentiment_col not in existing_df.columns
            or self.llm_sentiment_col not in extended_df.columns
        ):
            return False
        if signature_path.exists():
            try:
                actual_signature = json.loads(signature_path.read_text(encoding="utf-8"))
                # 只要关键配置不同，就不复用旧缓存。
                if actual_signature != expected_signature:
                    if not self._market_signature_matches(actual_signature, expected_signature):
                        return False
            except json.JSONDecodeError:
                return False
        try:
            # 缓存即使签名一致，也必须通过矩形面板检查。
            self._assert_rectangular_panel(existing_df, self.existing_tickers, "existing")
            self._assert_rectangular_panel(extended_df, self.extended_tickers, "extended")
        except ValueError:
            return False
        existing_cached = set(existing_df["tic"].unique())
        extended_cached = set(extended_df["tic"].unique())
        date_min = pd.to_datetime(min(existing_df["date"].min(), extended_df["date"].min()))
        date_max = pd.to_datetime(max(existing_df["date"].max(), extended_df["date"].max()))
        start_date = pd.to_datetime(self.start_date)
        end_date = pd.to_datetime(self.end_date)
        return (
            # 这里要求 ticker 集合完全一致，防止旧缓存混入额外资产。
            set(self.existing_tickers) == existing_cached
            and set(self.extended_tickers) == extended_cached
            # 起点也允许少量非交易日误差，但不能复用缺少训练起始区间的缓存。
            and date_min <= start_date + pd.Timedelta(days=7)
            # Yahoo/Nasdaq 可能因为非交易日导致最后日期略早，所以允许 7 天误差。
            and date_max >= end_date - pd.Timedelta(days=7)
        )

    def _market_signature_matches(self, actual_signature: dict[str, Any], expected_signature: dict[str, Any]) -> bool:
        """离线 LLM 状态可在读缓存后合并；此时只要求行情缓存签名一致。"""
        if not (self.llm_enabled and self.llm_policy_sentiment_path):
            return False
        market_keys = [
            "start_date",
            "end_date",
            "existing_tickers",
            "extended_tickers",
            "tech_indicator_list",
        ]
        return all(actual_signature.get(key) == expected_signature.get(key) for key in market_keys)

    def _merge_llm_policy_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """把外部或在线生成的政策情绪分数合并到行情表。

        情绪分数约定为 1 到 5：
        1/2 偏负面，3 中性，4/5 偏正面。环境里会把它用于状态增强、
        PPO 权重调制和 DQN 奖励/Q 值偏置。no-LLM 配置不会进入这条路径。
        """
        if not self.llm_enabled:
            return df
        merged = df.copy()
        derived_cols = {
            "evidence_quality",
            "effective_news_impact",
            "missing_pattern_id",
            "days_since_last_news",
            "confidence_bin",
            "relevance_bin",
            "days_since_last_news_bin",
        }
        coverage_base_cols = ["news_impact_score", "confidence", "ticker_relevance", "no_news_mask"]
        extra_merge_cols = coverage_base_cols if derived_cols.intersection(self.llm_state_cols) else []
        llm_cols = [self.llm_sentiment_col, *self.llm_state_cols, *extra_merge_cols]
        llm_cols = list(dict.fromkeys(llm_cols))
        if self.llm_policy_sentiment_path and Path(self.llm_policy_sentiment_path).exists():
            # 支持 sentiment/emotion/llm_score 等常见列名，统一成配置指定列。
            drop_cols = [column for column in llm_cols if column in merged.columns]
            if drop_cols:
                merged = merged.drop(columns=drop_cols)
            policy_df = pd.read_csv(self.llm_policy_sentiment_path)
            policy_df.columns = policy_df.columns.str.strip()
            rename_map = {}
            for column in policy_df.columns:
                lowered = str(column).lower().strip()
                if lowered in ("symbol", "ticker"):
                    rename_map[column] = "tic"
                elif lowered in ("sentiment", "emotion", "llm_score"):
                    rename_map[column] = self.llm_sentiment_col
                elif lowered == "signal_missing_mask" and "no_news_mask" in self.llm_state_cols:
                    rename_map[column] = "no_news_mask"
            policy_df = policy_df.rename(columns=rename_map)
            required = {"date", "tic"}
            merge_cols = [column for column in llm_cols if column in policy_df.columns]
            if required.issubset(policy_df.columns) and merge_cols:
                merged = merged.merge(
                    policy_df[["date", "tic", *merge_cols]],
                    on=["date", "tic"],
                    how="left",
                )
        if self.llm_sentiment_col not in merged.columns:
            merged[self.llm_sentiment_col] = self.llm_neutral_level
        merged[self.llm_sentiment_col] = pd.to_numeric(merged[self.llm_sentiment_col], errors="coerce")
        # 情绪分数约定为 1-5；缺失或异常值回到 neutral，避免环境里出现 NaN。
        merged[self.llm_sentiment_col] = merged[self.llm_sentiment_col].fillna(self.llm_neutral_level).clip(1, 5)
        if derived_cols.intersection(self.llm_state_cols):
            for base_column, default in {
                "news_impact_score": 0.0,
                "confidence": 0.0,
                "ticker_relevance": 0.0,
                "no_news_mask": 1.0,
            }.items():
                if base_column not in merged.columns:
                    merged[base_column] = default
            merged = add_coverage_event_features(merged)
        for column in self.llm_state_cols:
            default = 1.0 if column == "no_news_mask" else 0.0
            if column not in merged.columns:
                merged[column] = default
            merged[column] = pd.to_numeric(merged[column], errors="coerce").fillna(default)
        return merged

    def _extract_level_from_text(self, text: object) -> float:
        """从 LLM 返回文本中提取 1-5 的离散情绪等级。"""
        match = re.search(r"[1-5]", str(text))
        return float(int(match.group(0))) if match else self.llm_neutral_level

    def _call_deepseek_sentiment(self, policy_text: str, tic: str, date_text: str) -> float:
        """调用在线 LLM 服务生成单条政策情绪分数，失败时回退到中性分。"""
        api_key = os.getenv(self.llm_api_key_env, "").strip()
        if not api_key:
            return self.llm_neutral_level

        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": "Return only one integer between 1 and 5."},
                {
                    "role": "user",
                    "content": (
                        "Score financial policy sentiment in {1,2,3,4,5}: "
                        "1=strong sell, 2=weak sell, 3=neutral, 4=weak buy, 5=strong buy. "
                        f"ticker={tic}; date={date_text}; policy_text={policy_text}"
                    ),
                },
            ],
            "temperature": 0.0,
        }
        endpoint = self.llm_api_base.rstrip("/") + "/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib_request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        for attempt in range(max(1, self.llm_retry_count + 1)):
            try:
                with urllib_request.urlopen(request, timeout=self.llm_request_timeout_sec) as response:
                    parsed = json.loads(response.read().decode("utf-8"))
                return float(np.clip(self._extract_level_from_text(parsed["choices"][0]["message"]["content"]), 1, 5))
            except Exception:
                # 网络/API 错误不让训练流程崩溃；最后统一返回 neutral。
                if attempt == self.llm_retry_count:
                    break
                time.sleep(0.6 * (attempt + 1))
        return self.llm_neutral_level

    def _load_policy_text_df(self) -> pd.DataFrame | None:
        """读取待打分的政策文本表，并标准化列名。"""
        if not self.llm_policy_text_path or not Path(self.llm_policy_text_path).exists():
            return None
        df = pd.read_csv(self.llm_policy_text_path)
        df.columns = df.columns.str.strip()
        rename_map = {}
        for column in df.columns:
            lowered = str(column).lower().strip()
            if lowered in ("symbol", "ticker"):
                rename_map[column] = "tic"
            elif lowered in ("text", "content", "policy", "policy_content"):
                rename_map[column] = "policy_text"
        df = df.rename(columns=rename_map)
        if "date" not in df.columns or "policy_text" not in df.columns:
            return None
        keep_cols = ["date", "policy_text"]
        if "tic" in df.columns:
            keep_cols.append("tic")
        return df[keep_cols].copy()

    def _ensure_llm_policy_sentiment(
        self,
        existing_df: pd.DataFrame,
        extended_df: pd.DataFrame,
        save_dir: Path,
    ) -> None:
        """必要时批量生成 LLM 情绪 CSV。

        默认配置使用离线情绪文件；只有 ``enable_online_sentiment`` 打开时才会访问 API。
        这能保证论文复现和本地 smoke 测试不依赖外部在线服务。
        """
        if not self.llm_enabled or not self.llm_enable_online_sentiment:
            return
        if self.llm_policy_sentiment_path and Path(self.llm_policy_sentiment_path).exists():
            return
        policy_df = self._load_policy_text_df()
        if policy_df is None:
            return

        all_assets = pd.concat(
            [existing_df[["date", "tic"]], extended_df[["date", "tic"]]],
            ignore_index=True,
        ).drop_duplicates()
        has_tic = "tic" in policy_df.columns
        records = []
        # 对每个交易日/资产生成情绪分数；如果政策文本按 ticker 提供，则优先精确匹配。
        for row in all_assets.itertuples(index=False):
            date_text = str(row.date)
            tic = str(row.tic)
            hit = policy_df[policy_df["date"] == date_text]
            if has_tic:
                hit_by_tic = hit[hit["tic"] == tic]
                if not hit_by_tic.empty:
                    hit = hit_by_tic
            score = self.llm_neutral_level if hit.empty else self._call_deepseek_sentiment(
                str(hit.iloc[0]["policy_text"]),
                tic=tic,
                date_text=date_text,
            )
            records.append({"date": date_text, "tic": tic, self.llm_sentiment_col: score})
            if self.llm_sleep_ms > 0:
                time.sleep(self.llm_sleep_ms / 1000.0)

        generated_path = Path(self.llm_policy_sentiment_path or save_dir / "llm_policy_sentiment_generated.csv")
        generated_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(generated_path, index=False)
        self.llm_policy_sentiment_path = str(generated_path)
