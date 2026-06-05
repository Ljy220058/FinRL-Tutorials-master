import pandas as pd
import numpy as np
from finrl.meta.preprocessor.yahoodownloader import YahooDownloader
from finrl.meta.preprocessor.preprocessors import FeatureEngineer
import os
import json
import re
import time
from urllib import request as urllib_request

class FinXploreDataLoader:
    def __init__(self, config):
        self.config = config
        self.start_date = config['env']['start_date']
        self.end_date = config['env']['end_date']
        self.existing_tickers = config['universe']['existing']
        self.extended_tickers = config['universe']['extended']
        
        # 作为特征使用的技术指标
        self.tech_indicator_list = [
            "macd", "boll_ub", "boll_lb", "rsi_30", "cci_30", "dx_30", "close_30_sma", "close_60_sma"
        ]
        llm_cfg = config.get('llm', {})
        self.llm_enabled = bool(llm_cfg.get('enabled', False))
        self.llm_sentiment_col = llm_cfg.get('sentiment_col', 'llm_sentiment')
        self.llm_neutral_level = float(llm_cfg.get('neutral_level', 3.0))
        self.llm_policy_sentiment_path = llm_cfg.get('policy_sentiment_path', None)
        self.llm_provider = llm_cfg.get('provider', 'deepseek')
        self.llm_model = llm_cfg.get('model', 'deepseek-chat')
        self.llm_api_base = llm_cfg.get('api_base', 'https://api.deepseek.com')
        self.llm_api_key_env = llm_cfg.get('api_key_env', 'DEEPSEEK_API_KEY')
        # 是否启用在线政策语义情绪分析
        self.llm_enable_online_sentiment = bool(llm_cfg.get('enable_online_sentiment', False))
        # 政策文本文件路径
        self.llm_policy_text_path = llm_cfg.get('policy_text_path', '')
        # 请求超时时间（秒）

        self.llm_request_timeout_sec = int(llm_cfg.get('request_timeout_sec', 30))
        self.llm_retry_count = int(llm_cfg.get('retry_count', 2))
        # 调用间隔（毫秒）
        self.llm_sleep_ms = int(llm_cfg.get('sleep_ms_between_calls', 80))

    def _download_and_clean(self, tickers, name):
        print(f"Downloading data for {name} universe: {tickers}")
        import yfinance as yf
        cache_dir = os.path.join(os.getcwd(), "custom_cache_dir")
        os.makedirs(cache_dir, exist_ok=True)
        yf.set_tz_cache_location(cache_dir)
        system_cfg = self.config.get('system', {})
        if bool(system_cfg.get('use_proxy', False)):
            port = int(system_cfg.get('http_proxy_port', 7890))
            url = system_cfg.get('proxy', f"http://127.0.0.1:{port}")
            try:
                proxy = {"http": url, "https": url}
                yf.set_config(proxy=proxy)
                os.environ["HTTP_PROXY"] = url
                os.environ["HTTPS_PROXY"] = url
                print(f"Proxy configured for yfinance: {url}")
            except Exception as e:
                print(f"Proxy configuration failed: {e}")
        
        df = YahooDownloader(start_date=self.start_date,
                             end_date=self.end_date,
                             ticker_list=tickers).fetch_data()
        
        # 计算收益率的百分比变化
        df['pct_change'] = df.groupby('tic')['close'].pct_change()
        
        # 每个标的首行 pct_change 为 NaN，需删除
        df = df.dropna(subset=['pct_change']).reset_index(drop=True)
        return df
    # 添加特征
    def _add_features(self, df):
        print("Engineering features...")
        fe = FeatureEngineer(
            use_technical_indicator=True,
            tech_indicator_list=self.tech_indicator_list,
            use_vix=False, 
            use_turbulence=False,
            user_defined_feature=False
        )
        processed_df = fe.preprocess_data(df)
        processed_df.columns = processed_df.columns.str.strip()
        if 'tic' not in processed_df.columns:
            rename_candidates = [c for c in processed_df.columns if str(c).lower().strip() in ('symbol', 'ticker')]
            if rename_candidates:
                processed_df = processed_df.rename(columns={rename_candidates[0]: 'tic'})
            else:
                if 'tic' in df.columns and df['tic'].nunique() == 1:
                    processed_df['tic'] = df['tic'].iloc[0]
                else:
                    if 'tic' in df.columns:
                        processed_df = processed_df.merge(
                            df[['date', 'close', 'tic']].drop_duplicates(),
                            on=['date', 'close'],
                            how='left'
                        )
        processed_df = processed_df.sort_values(['tic', 'date']).reset_index(drop=True)
        fill_cols = [c for c in processed_df.columns if c not in ['tic', 'date']]
        if fill_cols:
            processed_df[fill_cols] = processed_df.groupby('tic')[fill_cols].ffill()
        if 'tic' not in processed_df.columns and 'tic' in df.columns:
            processed_df = processed_df.merge(
                df[['date', 'close', 'tic']].drop_duplicates(),
                on=['date', 'close'],
                how='left'
            )
        processed_df = processed_df.dropna().reset_index(drop=True)
        return processed_df

    def _build_cache_signature(self):
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "existing_tickers": sorted(self.existing_tickers),
            "extended_tickers": sorted(self.extended_tickers),
            "tech_indicator_list": list(self.tech_indicator_list),
            "llm_enabled": self.llm_enabled,
            "llm_sentiment_col": self.llm_sentiment_col,
            "llm_policy_sentiment_path": self.llm_policy_sentiment_path,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_enable_online_sentiment": self.llm_enable_online_sentiment,
            "llm_policy_text_path": self.llm_policy_text_path
        }
    # 检查缓存是否匹配配置
    def _cache_matches_config(self, existing_df, extended_df):
        base_required = ['tic', 'date', 'close']
        for col in base_required:
            if col not in existing_df.columns or col not in extended_df.columns:
                return False
        if self.llm_enabled and (self.llm_sentiment_col not in existing_df.columns or self.llm_sentiment_col not in extended_df.columns):
            return False
        if 'pct_change' not in existing_df.columns or 'pct_change' not in extended_df.columns:
            return False
        for col in self.tech_indicator_list:
            if col not in existing_df.columns or col not in extended_df.columns:
                return False
        existing_cached = set(existing_df['tic'].unique().tolist())
        extended_cached = set(extended_df['tic'].unique().tolist())
        # 检查日期范围是否覆盖
        date_min = min(existing_df['date'].min(), extended_df['date'].min())
        date_max = max(existing_df['date'].max(), extended_df['date'].max())
        return (
            set(self.existing_tickers).issubset(existing_cached)
            and set(self.extended_tickers).issubset(extended_cached)
            and date_min <= self.start_date
            and date_max >= self.end_date
        )

    # 将政策语义情绪按(date, tic)并入市场数据
    def _merge_llm_policy_sentiment(self, df):
        if not self.llm_enabled:
            return df
        merged = df.copy()
        # 合并政策语义情绪数据
        if self.llm_policy_sentiment_path and os.path.exists(self.llm_policy_sentiment_path):
            # 读取政策语义情绪数据
            policy_df = pd.read_csv(self.llm_policy_sentiment_path)
            # 处理列名
            policy_df.columns = policy_df.columns.str.strip()
            rename_map = {}
            for c in policy_df.columns:
                lc = str(c).lower().strip()
                if lc in ('symbol', 'ticker'):
                    rename_map[c] = 'tic'
                elif lc in ('sentiment', 'emotion', 'llm_score'):
                    rename_map[c] = self.llm_sentiment_col
            if rename_map:
                policy_df = policy_df.rename(columns=rename_map)
            required_cols = {'date', 'tic', self.llm_sentiment_col}
            if required_cols.issubset(set(policy_df.columns)):
                policy_df = policy_df[['date', 'tic', self.llm_sentiment_col]].copy()
                merged = merged.merge(policy_df, on=['date', 'tic'], how='left')
        if self.llm_sentiment_col not in merged.columns:
            merged[self.llm_sentiment_col] = self.llm_neutral_level
        merged[self.llm_sentiment_col] = pd.to_numeric(merged[self.llm_sentiment_col], errors='coerce')
        merged[self.llm_sentiment_col] = merged[self.llm_sentiment_col].fillna(self.llm_neutral_level).clip(1, 5)
        return merged

    def _extract_level_from_text(self, text):
        if text is None:
            return self.llm_neutral_level
        matched = re.search(r"[1-5]", str(text))
        if matched is None:
            return self.llm_neutral_level
        return float(int(matched.group(0)))
    # 调用Deepseek API获取政策语义情绪
    # 从Deepseek API获取政策语义情绪    
    def _call_deepseek_sentiment(self, policy_text, tic, date_text):
        api_key = os.getenv(self.llm_api_key_env, "").strip()
        if api_key == "":
            return self.llm_neutral_level
        endpoint = self.llm_api_base.rstrip("/") + "/chat/completions"
        prompt = (
            # 模型提示
            "You are a financial policy sentiment scorer. "
            "Score sentiment level in {1,2,3,4,5} where 1=strong sell, 2=weak sell, 3=neutral, 4=weak buy, 5=strong buy. "
            "Only output one integer.\n"
            f"ticker={tic}\n"
            f"date={date_text}\n"
            f"policy_text={policy_text}"
        )
        payload = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": "Return only one integer between 1 and 5."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.0
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(
            endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            },
            method="POST"
        )
        attempts = max(1, self.llm_retry_count + 1)
        for i in range(attempts):
            try:
                with urllib_request.urlopen(req, timeout=self.llm_request_timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                content = parsed["choices"][0]["message"]["content"]
                return float(np.clip(self._extract_level_from_text(content), 1.0, 5.0))
            except Exception:
                if i == attempts - 1:
                    break
                time.sleep(0.6 * (i + 1))
        return self.llm_neutral_level

    def _load_policy_text_df(self):
        if not self.llm_policy_text_path:
            return None
        if not os.path.exists(self.llm_policy_text_path):
            return None
        df = pd.read_csv(self.llm_policy_text_path)
        df.columns = df.columns.str.strip()
        rename_map = {}
        for c in df.columns:
            lc = str(c).lower().strip()
            if lc in ("symbol", "ticker"):
                rename_map[c] = "tic"
            elif lc in ("text", "content", "policy", "policy_content"):
                rename_map[c] = "policy_text"
        if rename_map:
            df = df.rename(columns=rename_map)
        if "date" not in df.columns or "policy_text" not in df.columns:
            return None
        keep_cols = ["date", "policy_text"]
        if "tic" in df.columns:
            keep_cols.append("tic")
        return df[keep_cols].copy()
    
    def _ensure_llm_policy_sentiment(self, existing_df, extended_df, save_dir):
        if not self.llm_enabled:
            return
        if self.llm_policy_sentiment_path and os.path.exists(self.llm_policy_sentiment_path):
            return
        if not self.llm_enable_online_sentiment:
            return
        policy_df = self._load_policy_text_df()
        if policy_df is None:
            return
        all_assets = pd.concat(
            [existing_df[["date", "tic"]], extended_df[["date", "tic"]]],
            axis=0,
            ignore_index=True
        ).drop_duplicates().reset_index(drop=True)
        has_tic_in_policy = "tic" in policy_df.columns
        sentiment_records = []
        for row in all_assets.itertuples(index=False):
            date_text = str(row.date)
            tic = str(row.tic)
            if has_tic_in_policy:
                hit = policy_df[(policy_df["date"] == date_text) & (policy_df["tic"] == tic)]
                if hit.empty:
                    hit = policy_df[(policy_df["date"] == date_text)]
            else:
                hit = policy_df[(policy_df["date"] == date_text)]
            if hit.empty:
                score = self.llm_neutral_level
            else:
                policy_text = str(hit.iloc[0]["policy_text"])
                score = self._call_deepseek_sentiment(policy_text, tic=tic, date_text=date_text)
            sentiment_records.append({"date": date_text, "tic": tic, self.llm_sentiment_col: score})
            if self.llm_sleep_ms > 0:
                time.sleep(self.llm_sleep_ms / 1000.0)
        sentiment_df = pd.DataFrame(sentiment_records)
        generated_path = self.llm_policy_sentiment_path
        if not generated_path:
            generated_path = os.path.join(save_dir, "llm_policy_sentiment_generated.csv")
        os.makedirs(os.path.dirname(generated_path), exist_ok=True)
        sentiment_df.to_csv(generated_path, index=False)
        self.llm_policy_sentiment_path = generated_path

    def fetch_and_process_data(self, save_dir="data/processed"):
        os.makedirs(save_dir, exist_ok=True)
        existing_path = os.path.join(save_dir, "existing_universe.csv")
        extended_path = os.path.join(save_dir, "extended_universe.csv")
        signature_path = os.path.join(save_dir, "cache_signature.json")
        expected_signature = self._build_cache_signature()
        
        # 若已完成预处理则直接加载以节省时间
        if os.path.exists(existing_path) and os.path.exists(extended_path):
            print("Loading pre-processed data from disk...")
            existing_df = pd.read_csv(existing_path)
            extended_df = pd.read_csv(extended_path)
            existing_df.columns = existing_df.columns.str.strip()
            extended_df.columns = extended_df.columns.str.strip()
            
            if self._cache_matches_config(existing_df, extended_df):
                print("Local cache contains required data. Slicing to current config...")
                existing_df = existing_df[existing_df['tic'].isin(self.existing_tickers)].reset_index(drop=True)
                extended_df = extended_df[extended_df['tic'].isin(self.extended_tickers)].reset_index(drop=True)
                return existing_df, extended_df
            print("Cached data does not match current config. Rebuilding data...")

        # 1. 下载数据
        existing_df = self._download_and_clean(self.existing_tickers, "Existing")
        extended_df = self._download_and_clean(self.extended_tickers, "Extended")
        
        # 2. 特征工程
        existing_df = self._add_features(existing_df)
        extended_df = self._add_features(extended_df)
        self._ensure_llm_policy_sentiment(existing_df, extended_df, save_dir)
        # LLM增加：接入政策情绪并写入llm_sentiment列
        existing_df = self._merge_llm_policy_sentiment(existing_df)
        extended_df = self._merge_llm_policy_sentiment(extended_df)
        
        # 3. 保存数据
        for name, data in [("existing", existing_df), ("extended", extended_df)]:
            if 'tic' not in data.columns:
                raise ValueError(f"Processed {name} dataset missing required column: tic")
        existing_df.to_csv(existing_path, index=False)
        extended_df.to_csv(extended_path, index=False)
        with open(signature_path, "w", encoding="utf-8") as f:
            json.dump(expected_signature, f, ensure_ascii=False, indent=2)
        print(f"Data saved to {save_dir}")
        
        return existing_df, extended_df
