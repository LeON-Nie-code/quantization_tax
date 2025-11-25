#!/usr/bin/env python3
"""
Hidden States分析脚本
用于深度墙的物理证据收集
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import json

from src.models import ModelLoader, QuantizationMethod
from src.data import DataLoader
from src.utils import HiddenStatesAnalyzer, Visualizer


def main():
    parser = argparse.ArgumentParser(description="Analyze hidden states for depth wall evidence")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/full_experiment.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of samples to analyze"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"Hidden States Analysis")
    print(f"Config: {args.config}")
    
    # 创建输出目录
    output_dir = Path(config['experiment']['output_dir']) / "hidden_states"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    data_path = config['data']['data_path']
    data_loader = DataLoader(data_path)
    dataset = data_loader.load(max_samples=args.num_samples)
    
    # 加载参考模型（FP16）
    print("\nLoading reference model (FP16)...")
    model_loader = ModelLoader(device=config.get('device', 'auto'))
    
    ref_model_name = config.get('analysis', {}).get('reference_model', 'llama-3.1-8b')
    model_fp16, tokenizer = model_loader.load_model(
        model_name=ref_model_name,
        quantization_method=QuantizationMethod.FP16
    )
    
    # 加载量化模型
    print("Loading quantized model (NF4)...")
    model_quant, _ = model_loader.load_model(
        model_name=ref_model_name,
        quantization_method=QuantizationMethod.NF4
    )
    
    # 创建分析器
    analyzer = HiddenStatesAnalyzer(device=config.get('device', 'auto'))
    
    # 分析
    print(f"\nAnalyzing {len(dataset)} samples...")
    prompts = [sample['prompt'] for sample in dataset]
    
    results = analyzer.compare_models(
        model_fp16=model_fp16,
        model_quantized=model_quant,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=50
    )
    
    # 聚合结果
    aggregated = analyzer.aggregate_results(results)
    
    print("\n" + "="*80)
    print("Analysis Results:")
    print("="*80)
    print(f"Divergence Rate: {aggregated['divergence_rate']:.2%}")
    if aggregated['mean_divergence_step'] is not None:
        print(f"Mean Divergence Step: {aggregated['mean_divergence_step']:.2f} ± {aggregated['std_divergence_step']:.2f}")
    print(f"Mean Similarity: {aggregated['mean_similarity']:.4f} ± {aggregated['std_similarity']:.4f}")
    print("="*80)
    
    # 保存结果
    output_file = output_dir / "hidden_states_analysis.json"
    with open(output_file, 'w') as f:
        json.dump({
            "aggregated": aggregated,
            "samples": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Results saved to {output_file}")
    
    # 可视化
    print("\nGenerating visualizations...")
    visualizer = Visualizer(output_dir=output_dir)
    
    visualizer.plot_hidden_states_similarity({
        "samples": results
    })
    
    print("✓ Visualizations saved")


if __name__ == "__main__":
    main()

