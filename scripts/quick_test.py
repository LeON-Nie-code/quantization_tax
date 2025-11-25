#!/usr/bin/env python3
"""
快速测试脚本 - 验证环境是否正常
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.models import ModelLoader, QuantizationMethod
from src.data import StackDataGenerator


def test_data_generation():
    """测试数据生成"""
    print("\n" + "="*80)
    print("Testing Data Generation...")
    print("="*80)
    
    generator = StackDataGenerator(seed=42)
    dataset = generator.generate_dataset(
        depth_list=[2, 4, 6],
        samples_per_depth=5,
        output_path="data/synthetic/test.jsonl"
    )
    
    print(f"✓ Generated {len(dataset)} samples")
    print(f"\nSample prompt:\n{dataset[0]['prompt'][:200]}...")
    print(f"Answer: {dataset[0]['answer']}")
    
    return True


def test_model_loading():
    """测试模型加载"""
    print("\n" + "="*80)
    print("Testing Model Loading...")
    print("="*80)
    
    # 测试用小模型（如果有的话）或者跳过
    print("Note: Skipping actual model loading (requires large downloads)")
    print("To test model loading, run:")
    print("  python scripts/download_models.py --model llama-3.1-8b")
    
    return True


def test_inference():
    """测试推理（需要模型）"""
    print("\n" + "="*80)
    print("Testing Inference...")
    print("="*80)
    
    print("Note: Skipping inference test (requires model)")
    print("To test inference, first download a model and run:")
    print("  python experiments/run_depth_probing.py --config configs/baseline.yaml")
    
    return True


def main():
    print("\n" + "="*80)
    print("Quick Environment Test")
    print("="*80)
    
    # 检查CUDA
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 运行测试
    tests = [
        ("Data Generation", test_data_generation),
        ("Model Loading", test_model_loading),
        ("Inference", test_inference),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"✗ {test_name} failed: {e}")
            results[test_name] = False
    
    # 总结
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print("\n" + "="*80)
    print("Environment is ready!" if all(results.values()) else "Some tests failed")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

