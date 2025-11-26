#!/usr/bin/env python3
"""
深度探测实验主脚本
"""

import sys
from pathlib import Path

# 添加src到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import yaml
import json
import time
from datetime import datetime

from src.models import ModelLoader, QuantizationMethod
from src.data import DataLoader
from src.inference import InferenceEngine
from src.evaluation import Evaluator
from src.utils import Visualizer


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_single_experiment(
    model_name: str,
    quant_method: str,
    data_path: str,
    config: dict
) -> dict:
    """
    运行单个实验
    
    Args:
        model_name: 模型名称
        quant_method: 量化方法
        data_path: 数据路径
        config: 配置字典
        
    Returns:
        实验结果
    """
    print(f"\n{'='*80}")
    print(f"Running: {model_name} | {quant_method}")
    print(f"{'='*80}\n")
    
    # 加载模型
    print("Loading model...")
    model_loader = ModelLoader(device=config.get('device', 'auto'))
    
    quant_method_enum = QuantizationMethod(quant_method)
    model, tokenizer = model_loader.load_model(
        model_name=model_name,
        quantization_method=quant_method_enum
    )
    
    # 加载数据
    print("Loading data...")
    data_loader = DataLoader(data_path)
    dataset = data_loader.load()
    
    # 创建推理引擎
    print("Initializing inference engine...")
    inference_config = config.get('inference', {})
    engine = InferenceEngine(
        model=model,
        tokenizer=tokenizer,
        device=config.get('device', 'auto'),
        max_new_tokens=inference_config.get('max_new_tokens', 512),
        temperature=inference_config.get('temperature', 0.7),
        top_p=inference_config.get('top_p', 0.9),
        repetition_penalty=inference_config.get('repetition_penalty', 1.1)
    )
    
    # 推理
    print(f"Running inference on {len(dataset)} samples...")
    start_time = time.time()
    
    prompts = [sample['prompt'] for sample in dataset]
    predictions = engine.generate(
        prompts=prompts,
        batch_size=inference_config.get('batch_size', 1)
    )
    
    inference_time = time.time() - start_time
    print(f"Inference completed in {inference_time:.2f}s")
    
    # 评估
    print("Evaluating results...")
    evaluator = Evaluator()
    
    # 整体评估
    overall_metrics = evaluator.evaluate_batch(predictions, dataset)
    
    # 按深度评估
    depth_metrics = evaluator.evaluate_by_depth(predictions, dataset)
    
    # 深度墙分析
    depth_wall_metrics = evaluator.compute_depth_wall_metrics(depth_metrics)
    
    # 构建结果
    result = {
        "model": model_name,
        "quantization": quant_method,
        "overall": overall_metrics,
        "by_depth": depth_metrics,
        "depth_wall": depth_wall_metrics,
        "inference_time": inference_time,
        "timestamp": datetime.now().isoformat()
    }
    
    print(f"\nOverall Accuracy: {overall_metrics['accuracy']:.4f}")
    print(f"Depth Wall: {depth_wall_metrics.get('wall_depth', 'Not detected')}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Run depth probing experiments")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/baseline.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--model_filter",
        type=str,
        default=None,
        help="Filter models by name (substring match)"
    )
    parser.add_argument(
        "--quant_filter",
        type=str,
        default=None,
        help="Filter quantization methods (substring match)"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")
    print(f"Experiment: {config['experiment']['name']}")
    
    # 创建输出目录
    output_dir = Path(config['experiment']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取实验参数
    if 'models' in config:
        # 多模型实验
        model_configs = config['models']
    else:
        # 单模型实验
        model_configs = [{
            'name': config['model']['name'],
            'quantization_methods': config['model']['quantization_methods']
        }]
    
    data_path = config['data']['data_path']
    
    # 运行所有实验
    all_results = {}
    
    for model_config in model_configs:
        model_name = model_config['name']
        
        # 过滤模型
        if args.model_filter and args.model_filter not in model_name:
            continue
            
        quant_methods = model_config['quantization_methods']
        
        for quant_method in quant_methods:
            # 过滤量化方法
            if args.quant_filter and args.quant_filter not in quant_method:
                continue
                
            result = run_single_experiment(
                model_name=model_name,
                quant_method=quant_method,
                data_path=data_path,
                config=config
            )
            
            # 保存结果
            result_key = f"{model_name}_{quant_method}"
            all_results[result_key] = result
            
            # 保存单个结果
            result_file = output_dir / f"{result_key}.json"
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"✓ Results saved to {result_file}")
    
    # 保存汇总结果
    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Summary saved to {summary_file}")
    
    # 可视化
    if config.get('evaluation', {}).get('plot_results', True):
        print("\nGenerating visualizations...")
        visualizer = Visualizer(output_dir=output_dir)
        
        # 提取depth_results用于绘图
        depth_results = {}
        for key, result in all_results.items():
            depth_results[key] = result['by_depth']
        
        visualizer.plot_accuracy_by_depth(depth_results)
        print("✓ Visualizations saved")
    
    print(f"\n{'='*80}")
    print("All experiments completed!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

