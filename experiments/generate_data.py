#!/usr/bin/env python3
"""
数据生成脚本
"""

import sys
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
from src.data import StackDataGenerator, ChainReasoningGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic reasoning data")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--data_type",
        type=str,
        choices=["stack", "chain"],
        default="stack",
        help="Type of data to generate"
    )
    parser.add_argument(
        "--depth_range",
        type=str,
        default="2,4,6,8,10,15,20,25",
        help="Comma-separated list of depths"
    )
    parser.add_argument(
        "--samples_per_depth",
        type=int,
        default=100,
        help="Number of samples per depth"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    # 解析深度列表
    depth_list = [int(d) for d in args.depth_range.split(',')]
    
    # 确定输出路径
    if args.output is None:
        args.output = f"data/synthetic/{args.data_type}_depth_{min(depth_list)}-{max(depth_list)}.jsonl"
    
    print(f"Generating {args.data_type} data...")
    print(f"Depths: {depth_list}")
    print(f"Samples per depth: {args.samples_per_depth}")
    print(f"Output: {args.output}")
    
    # 生成数据
    if args.data_type == "stack":
        generator = StackDataGenerator(seed=args.seed)
        dataset = generator.generate_dataset(
            depth_list=depth_list,
            samples_per_depth=args.samples_per_depth,
            output_path=args.output
        )
    elif args.data_type == "chain":
        generator = ChainReasoningGenerator(seed=args.seed)
        dataset = generator.generate_dataset(
            depth_list=depth_list,
            samples_per_depth=args.samples_per_depth,
            output_path=args.output
        )
    else:
        raise ValueError(f"Unknown data type: {args.data_type}")
    
    print(f"\n✓ Generated {len(dataset)} samples")
    print(f"✓ Saved to {args.output}")


if __name__ == "__main__":
    main()

