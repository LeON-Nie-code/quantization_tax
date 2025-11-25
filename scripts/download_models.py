#!/usr/bin/env python3
"""
模型下载脚本
"""

import argparse
from huggingface_hub import snapshot_download


MODELS = {
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen-2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-2.5-math-7b": "Qwen/Qwen2.5-Math-7B-Instruct",
}


def download_model(model_name: str, cache_dir: str = None):
    """
    下载模型
    
    Args:
        model_name: 模型名称
        cache_dir: 缓存目录
    """
    if model_name not in MODELS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODELS.keys())}")
        return
    
    model_id = MODELS[model_name]
    print(f"Downloading {model_id}...")
    
    try:
        snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            resume_download=True
        )
        print(f"✓ {model_name} downloaded successfully")
    except Exception as e:
        print(f"✗ Error downloading {model_name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download models from HuggingFace")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        help=f"Model to download. Options: {list(MODELS.keys())} or 'all'"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Cache directory for downloaded models"
    )
    
    args = parser.parse_args()
    
    if args.model == "all":
        for model_name in MODELS:
            download_model(model_name, args.cache_dir)
    else:
        download_model(args.model, args.cache_dir)


if __name__ == "__main__":
    main()

