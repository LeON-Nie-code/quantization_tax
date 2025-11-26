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
        default=None,
        help="Type of data to generate (overrides config)"
    )
    parser.add_argument(
        "--depth_range",
        type=str,
        default=None,
        help="Comma-separated list of depths (overrides config)"
    )
    parser.add_argument(
        "--samples_per_depth",
        type=int,
        default=None,
        help="Number of samples per depth (overrides config)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (overrides config)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config)"
    )
    
    args = parser.parse_args()
    
    # 加载配置文件
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded config from {args.config}")
    
    # 从配置文件或命令行参数获取设置
    data_config = config.get('data', {})
    
    data_type = args.data_type if args.data_type else data_config.get('type', 'stack')
    samples_per_depth = args.samples_per_depth if args.samples_per_depth else data_config.get('samples_per_depth', 100)
    seed = args.seed if args.seed else data_config.get('seed', 42)
    output_path = args.output if args.output else data_config.get('data_path', None)
    
    # 解析深度列表
    if args.depth_range:
        depth_list = [int(d) for d in args.depth_range.split(',')]
    else:
        depth_list = data_config.get('depth_list', [2, 4, 6, 8, 10, 15, 20, 25])
    
    # 确定输出路径
    if output_path is None:
        output_path = f"data/synthetic/{data_type}_depth_{min(depth_list)}-{max(depth_list)}.jsonl"
    
    print(f"Generating {data_type} data...")
    print(f"Depths: {depth_list}")
    print(f"Samples per depth: {samples_per_depth}")
    print(f"Output: {output_path}")
    
    # 生成数据
    if data_type == "stack":
        generator = StackDataGenerator(seed=seed)
        dataset = generator.generate_dataset(
            depth_list=depth_list,
            samples_per_depth=samples_per_depth,
            output_path=output_path
        )
    elif data_type == "chain":
        generator = ChainReasoningGenerator(seed=seed)
        dataset = generator.generate_dataset(
            depth_list=depth_list,
            samples_per_depth=samples_per_depth,
            output_path=output_path
        )
    else:
        raise ValueError(f"Unknown data type: {data_type}")
    
    print(f"\n✓ Generated {len(dataset)} samples")
    print(f"✓ Saved to {output_path}")


if __name__ == "__main__":
    main()

