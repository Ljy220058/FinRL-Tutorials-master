import os
import sys
import yaml

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_loader import FinXploreDataLoader


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(config_arg):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_path = os.path.join(base_dir, config_arg)
    save_dir = os.path.join(base_dir, "data", "processed")
    return base_dir, config_path, save_dir


def remove_cached_files(save_dir):
    targets = [
        os.path.join(save_dir, "existing_universe.csv"),
        os.path.join(save_dir, "extended_universe.csv"),
        os.path.join(save_dir, "cache_signature.json"),
    ]
    for p in targets:
        if os.path.exists(p):
            os.remove(p)
            print(f"removed cache: {p}")


def run_prepare(config_arg="configs/baseline.yaml", force_rebuild=False):
    _, config_path, save_dir = resolve_paths(config_arg)
    config = load_config(config_path)
    llm_cfg = config.get("llm", {})
    policy_text_path = llm_cfg.get("policy_text_path", "")
    if not policy_text_path or (not os.path.exists(policy_text_path)):
        print(f"policy_text_path not found: {policy_text_path}")
    api_key_env = llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
    api_key = os.getenv(api_key_env, "")
    print(f"{api_key_env} set: {bool(api_key)}")
    if force_rebuild:
        os.makedirs(save_dir, exist_ok=True)
        remove_cached_files(save_dir)
    loader = FinXploreDataLoader(config)
    existing_df, extended_df = loader.fetch_and_process_data(save_dir=save_dir)
    print(f"existing rows: {len(existing_df)}")
    print(f"extended rows: {len(extended_df)}")
    print(f"output dir: {save_dir}")
    sentiment_col = config.get("llm", {}).get("sentiment_col", "llm_sentiment")
    if sentiment_col in existing_df.columns and sentiment_col in extended_df.columns:
        print(f"sentiment column: {sentiment_col}")
    if getattr(loader, "llm_policy_sentiment_path", ""):
        print(f"sentiment file: {loader.llm_policy_sentiment_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    run_prepare(args.config, force_rebuild=args.force_rebuild)
