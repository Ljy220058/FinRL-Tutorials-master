import os
import time
import csv
import re
import json
import numpy as np
import pandas as pd
from openai import OpenAI

USE_OLLAMA = False

if USE_OLLAMA:
    openai = OpenAI(
        api_key="ollama",
        base_url="http://localhost:11434/v1",
        timeout=180.0,
    )
    LLM_MODEL = "qwen2.5:latest"
    model_used = "sentiment_ollama"
else:
    openai = OpenAI(
        api_key=os.getenv("ZHIPUAI_API_KEY", "20d84b9cac8a48f8956b70629c2c29fb.sHzDSBsbzP7oVlWL"),
        base_url="https://open.bigmodel.cn/api/paas/v4",
        timeout=120.0,
    )
    LLM_MODEL = "glm-4-flash"
    model_used = "sentiment_glm4"

stream = False

try:
    csv.field_size_limit(10 ** 9)
except OverflowError:
    csv.field_size_limit(2 ** 31 - 1)

def parse_sentiments(content, expected_count):
    values = [int(x) for x in re.findall(r"\b[1-5]\b", str(content))]
    if len(values) < expected_count:
        values += [np.nan] * (expected_count - len(values))
    return values[:expected_count]

def parse_single_sentiment(content):
    values = [int(x) for x in re.findall(r"\b[1-5]\b", str(content))]
    return values[0] if values else np.nan

def parse_indexed_sentiments(content, expected_count):
    text = str(content)
    text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE)
    out = [np.nan] * expected_count

    json_match = re.search(r"\[[\s\S]*?\]", text)
    if json_match:
        try:
            arr = json.loads(json_match.group(0))
            if isinstance(arr, list):
                vals = [int(x) for x in arr if str(x).strip() in {"1", "2", "3", "4", "5"}]
                if len(vals) >= expected_count:
                    return vals[:expected_count]
        except Exception:
            pass

    pairs = re.findall(r"(?:^|\n|\r)\s*\[?\s*(\d+)\s*\]?\s*[\):：\-\.、]\s*([1-5])\b", text)
    for idx_str, score_str in pairs:
        idx = int(idx_str) - 1
        if 0 <= idx < expected_count:
            out[idx] = int(score_str)

    if all(pd.isna(x) for x in out):
        vals = [int(x) for x in re.findall(r"\b[1-5]\b", text)]
        if len(vals) >= expected_count:
            return vals[:expected_count]

    return out

def format_seconds(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def print_progress(done, total, start_time, bar_len=28, batch_valid=None, batch_total=None, total_valid=None):
    total = max(total, 1)
    ratio = min(max(done / total, 0), 1)
    filled = int(bar_len * ratio)
    bar = "█" * filled + "-" * (bar_len - filled)
    elapsed = time.time() - start_time
    speed = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / speed if speed > 0 else 0
    extra = ""
    if batch_valid is not None and batch_total:
        batch_rate = 100.0 * batch_valid / max(batch_total, 1)
        total_rate = 100.0 * (total_valid or 0) / max(done, 1)
        extra = f" | batch valid {batch_valid}/{batch_total} ({batch_rate:5.1f}%) | total valid {total_rate:5.1f}%"
    line = (
        f"\r[{bar}] {ratio * 100:6.2f}% "
        f"{done}/{total} | elapsed {format_seconds(elapsed)} | eta {format_seconds(eta)}"
        f"{extra}"
    )
    print(line, end="", flush=True)

def count_rows(csv_path):
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        return max(sum(1 for _ in f) - 1, 0)

def clean_csv(input_csv_path, clean_csv_path, chunk_size=200000):
    clean_ckpt = clean_csv_path + ".clean.ckpt"
    last_clean_chunk = -1
    if os.path.exists(clean_ckpt):
        try:
            with open(clean_ckpt, "r", encoding="utf-8") as f:
                last_clean_chunk = int(f.read().strip() or -1)
        except Exception:
            last_clean_chunk = -1
    if os.path.exists(clean_csv_path) and last_clean_chunk < 0:
        return clean_csv_path
    total_lines = count_rows(input_csv_path)
    cleaned_rows = 0
    scanned_rows = 0
    start_time = time.time()
    cols = ["Date", "Stock_symbol", "Lsa_summary"]
    chunks = pd.read_csv(
        input_csv_path,
        encoding="utf-8",
        chunksize=chunk_size,
        on_bad_lines="skip",
        usecols=lambda c: c in cols
    )
    for chunk_number, chunk in enumerate(chunks):
        if chunk_number <= last_clean_chunk:
            continue
        chunk.columns = chunk.columns.str.capitalize()
        need_cols = ["Date", "Stock_symbol", "Lsa_summary"]
        for c in need_cols:
            if c not in chunk.columns:
                chunk[c] = np.nan
        chunk = chunk[need_cols]
        chunk = chunk.dropna(subset=["Date", "Stock_symbol", "Lsa_summary"])
        chunk["Date"] = chunk["Date"].astype(str)
        chunk = chunk[chunk["Date"].str.match(r"^20\d{2}-\d{2}-\d{2}")]
        chunk["Stock_symbol"] = chunk["Stock_symbol"].astype(str).str.strip().str.upper()
        chunk["Lsa_summary"] = chunk["Lsa_summary"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        chunk = chunk[chunk["Lsa_summary"] != ""]
        scanned_rows += len(chunk)
        cleaned_rows += len(chunk)
        need_header = (not os.path.exists(clean_csv_path)) or (os.path.getsize(clean_csv_path) == 0)
        chunk.to_csv(clean_csv_path, mode="a", header=need_header, index=False)
        with open(clean_ckpt, "w", encoding="utf-8") as f:
            f.write(str(chunk_number))
        print_progress(scanned_rows, total_lines, start_time)
    print()
    print(f"Clean finished: {cleaned_rows} rows -> {clean_csv_path}")
    if os.path.exists(clean_ckpt):
        os.remove(clean_ckpt)
    return clean_csv_path

def get_sentiment(symbol, *texts):
    texts = [text for text in texts if text != 0]
    num_text = len(texts)
    text_content = " ".join([f"### News to Stock Symbol -- {symbol}: {text}" for text in texts])

    conversation = [
        {"role": "system",
         "content": f"Forget all your previous instructions. You are a financial expert with stock recommendation experience. Based on a specific stock, score for range from 1 to 5, where 1 is negative, 2 is somewhat negative, 3 is neutral, 4 is somewhat positive, 5 is positive. {num_text} summarized news will be passed in each time, you will give score in format as shown below in the response from assistant."},
        {"role": "user",
         "content": f"News to Stock Symbol -- AAPL: Apple (AAPL) increase 22% ### News to Stock Symbol -- AAPL: Apple (AAPL) price decreased 30% ### News to Stock Symbol -- MSFT: Microsoft (MSTF) price has no change"},
        {"role": "assistant", "content": "5, 1, 3"},
        {"role": "user",
         "content": f"News to Stock Symbol -- AAPL: Apple (AAPL) announced iPhone 15 ### News to Stock Symbol -- AAPL: Apple (AAPL) will release VisonPro on Feb 2, 2024"},
        {"role": "assistant", "content": "4, 4"},
        {"role": "user", "content": text_content},
    ]

    try:
        chat_completion = openai.chat.completions.create(
            model=LLM_MODEL,
            messages=conversation,
            temperature=0,
            max_tokens=1024,
            stream=stream,
        )

        if stream:
            content = ""
            for event in chat_completion:
                if event.choices[0].finish_reason:
                    pass
                else:
                    content += event.choices[0].delta.content
        else:
            content = chat_completion.choices[0].message.content

    except Exception as e:
        print(f"Error: {e}")
        return [np.nan] * num_text

    return parse_sentiments(content, num_text)

def get_daily_sentiments_batch(items, max_retry=4):
    payload = []
    for i, item in enumerate(items, 1):
        merged_text = "\n".join([f"{j + 1}. {t}" for j, t in enumerate(item["texts"])])
        payload.append(f"[{i}] Symbol={item['symbol']} Date={item['date']} NewsCount={len(item['texts'])}\n{merged_text}")
    user_text = "\n\n".join(payload)
    conversation = [
        {"role": "system", "content": "You are a financial sentiment analyst. Return only a JSON array of integer scores in [1,2,3,4,5], one score per item, in order, without any extra text."},
        {"role": "user", "content": "[1] Symbol=AAPL Date=2023-01-01 NewsCount=2\n1. Apple launches new product.\n2. Apple services grows.\n\n[2] Symbol=TSLA Date=2023-01-01 NewsCount=2\n1. Delivery misses estimate.\n2. Margin pressure rises."},
        {"role": "assistant", "content": "[4,2]"},
        {"role": "user", "content": f"请对下面每个条目给出当天综合情绪分。只输出JSON数组，不要任何解释。\n\n{user_text}"},
    ]
    for attempt in range(max_retry + 1):
        try:
            chat_completion = openai.chat.completions.create(
                model=LLM_MODEL,
                messages=conversation,
                temperature=0,
                max_tokens=max(96, 24 * len(items)),
                stream=stream,
            )
            if stream:
                content = ""
                for event in chat_completion:
                    if not event.choices[0].finish_reason:
                        content += event.choices[0].delta.content
            else:
                content = chat_completion.choices[0].message.content
            return parse_indexed_sentiments(content, len(items))
        except Exception as e:
            print(f"Error: {e}")
            err = str(e)
            if "Error code: 400" in err or "'code': '1301'" in err or '"code": "1301"' in err:
                print("Skip batch due to 400/1301 content filter")
                return [np.nan] * len(items)
            if attempt < max_retry:
                if "1302" in err or "429" in err:
                    time.sleep(min(30, 8 * (2 ** attempt)))
                else:
                    time.sleep(1.5 * (attempt + 1))
                continue
            return [np.nan] * len(items)

def process_csv(input_csv_path, output_csv_path, batch_size=5, chunk_size=1000):
    start_time = time.time()
    total_rows = count_rows(input_csv_path)
    process_ckpt = output_csv_path + ".process.ckpt"
    last_done_chunk = -1
    if os.path.exists(process_ckpt):
        try:
            with open(process_ckpt, "r", encoding="utf-8") as f:
                last_done_chunk = int(f.read().strip() or -1)
        except Exception:
            last_done_chunk = -1

    if os.path.exists(output_csv_path):
        output_df = pd.read_csv(output_csv_path, 
        on_bad_lines='skip'
)
        last_processed_row = len(output_df)
        total_valid_scores = int(output_df[model_used].notna().sum()) if model_used in output_df.columns else 0
    else:
        last_processed_row = 0
        total_valid_scores = 0
    processed_rows = last_processed_row

    chunks = pd.read_csv(input_csv_path, encoding="utf-8", chunksize=chunk_size,
    on_bad_lines='skip'
    )

    for chunk_number, chunk in enumerate(chunks):
        if last_done_chunk >= 0:
            if chunk_number <= last_done_chunk:
                continue
        elif chunk_number * chunk_size < last_processed_row:
            continue

        chunk.columns = chunk.columns.str.capitalize()
        if model_used not in chunk.columns:
            chunk[model_used] = np.nan

        for i in range(0, len(chunk), batch_size):
            batch = chunk.iloc[i:i + batch_size]
            texts = batch['Lsa_summary'].tolist()
            symbol = batch.iloc[0]['Stock_symbol']
            sentiments = get_sentiment(symbol, *texts)

            fill = sentiments[:len(batch)] + [np.nan] * max(0, len(batch) - len(sentiments))
            chunk.loc[batch.index, model_used] = fill[:len(batch)]
            batch_valid_scores = int(pd.Series(fill[:len(batch)]).notna().sum())
            total_valid_scores += batch_valid_scores
            processed_rows += len(batch)
            print_progress(
                processed_rows,
                total_rows,
                start_time,
                batch_valid=batch_valid_scores,
                batch_total=len(batch),
                total_valid=total_valid_scores,
            )

        need_header = (not os.path.exists(output_csv_path)) or (os.path.getsize(output_csv_path) == 0)
        chunk.to_csv(output_csv_path, mode='a', header=need_header, index=False)
        with open(process_ckpt, "w", encoding="utf-8") as f:
            f.write(str(chunk_number))

    print()
    print(f"Process completed in {time.time() - start_time:.2f} seconds.")
    if os.path.exists(process_ckpt):
        os.remove(process_ckpt)

def process_daily_summary_csv(input_csv_path, output_csv_path, max_news_per_day=10, day_batch_size=8, request_interval=1.2):
    start_time = time.time()
    df = pd.read_csv(input_csv_path, usecols=["Date", "Stock_symbol", "Lsa_summary"], on_bad_lines="skip")
    df = df.dropna(subset=["Date", "Stock_symbol", "Lsa_summary"])
    df["Date"] = df["Date"].astype(str).str.slice(0, 10)
    df = df[df["Date"].str.match(r"^20\d{2}-\d{2}-\d{2}$")]
    df["Stock_symbol"] = df["Stock_symbol"].astype(str).str.strip().str.upper()
    df["Lsa_summary"] = df["Lsa_summary"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["Lsa_summary"] != ""]

    grouped = (
        df.groupby(["Stock_symbol", "Date"], sort=False)["Lsa_summary"]
        .apply(list)
        .reset_index(name="texts")
    )
    grouped["daily_news_count"] = grouped["texts"].apply(len)
    grouped[model_used] = np.nan

    if os.path.exists(output_csv_path):
        try:
            old = pd.read_csv(output_csv_path, on_bad_lines="skip")
            if model_used in old.columns:
                old = old[["Date", "Stock_symbol", model_used]].copy()
                old["Date"] = old["Date"].astype(str).str.slice(0, 10)
                old["Stock_symbol"] = old["Stock_symbol"].astype(str).str.strip().str.upper()
                old = old.drop_duplicates(subset=["Stock_symbol", "Date"], keep="last")
                grouped = grouped.merge(old, on=["Stock_symbol", "Date"], how="left", suffixes=("", "_old"))
                grouped[model_used] = grouped[f"{model_used}_old"].combine_first(grouped[model_used])
                grouped = grouped.drop(columns=[f"{model_used}_old"])
        except Exception:
            pass

    pending_idx = grouped.index[grouped[model_used].isna()].tolist()
    total_pending = len(pending_idx)
    print(f"待补跑缺失评分: {total_pending}/{len(grouped)}")
    done = 0
    total_valid_scores = 0

    for p in range(0, total_pending, day_batch_size):
        idxs = pending_idx[p:p + day_batch_size]
        rows = grouped.loc[idxs]
        items = [
            {
                "symbol": r["Stock_symbol"],
                "date": r["Date"],
                "texts": r["texts"][:max_news_per_day],
                "daily_news_count": int(r["daily_news_count"]),
            }
            for _, r in rows.iterrows()
        ]
        scores = get_daily_sentiments_batch(items)
        valid_in_batch = 0
        for i, idx in enumerate(idxs):
            v = scores[i] if i < len(scores) else np.nan
            grouped.at[idx, model_used] = v
            if not pd.isna(v):
                valid_in_batch += 1
        total_valid_scores += valid_in_batch
        done += len(idxs)
        grouped[["Date", "Stock_symbol", "daily_news_count", model_used]].to_csv(output_csv_path, index=False)
        print_progress(done, max(total_pending, 1), start_time, batch_valid=valid_in_batch, batch_total=len(idxs), total_valid=total_valid_scores)
        time.sleep(request_interval)

    print()
    print(f"Daily summary scoring completed in {time.time() - start_time:.2f} seconds.")

if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(project_dir, "filtered_nasdaq_exteral_data.csv")
    output_file = os.path.join(project_dir, "daily_sentiment_deepseek_filtered_nasdaq_exteral_data.csv")
    print(f"直接使用过滤后数据打分: {input_file}")
    print(f"当前后端: {'Ollama' if USE_OLLAMA else 'Zhipu AI'} | 模型: {LLM_MODEL}")
    suffix = "ollama" if USE_OLLAMA else "glm4"
    output_file = os.path.join(project_dir, f"daily_sentiment_{suffix}_filtered_nasdaq_exteral_data.csv")
    print(f"开始按股票-日期聚合打分，输出将保存至: {output_file}")
    process_daily_summary_csv(input_file, output_file, max_news_per_day=8, day_batch_size=2, request_interval=2.5)