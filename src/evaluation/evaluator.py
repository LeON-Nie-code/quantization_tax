"""
评估器
用于评估模型生成结果的准确性
"""

import re
from typing import List, Dict, Any, Optional
import logging
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def extract_answer(text: str) -> Optional[str]:
    """
    从生成的文本中提取答案
    支持多种格式：
    - #### 123
    - The answer is 123
    - Final answer: 123
    
    Args:
        text: 生成的文本
        
    Returns:
        提取的答案（字符串）
    """
    # 格式1: #### <number>
    match = re.search(r'####\s*(-?\d+)', text)
    if match:
        return match.group(1)
    
    # 格式2: Answer is <number>
    match = re.search(r'(?:answer is|final answer is|result is)\s*[:=]?\s*(-?\d+)', text, re.IGNORECASE)
    if match:
        return match.group(1)
    
    # 格式3: 最后一个数字
    numbers = re.findall(r'(-?\d+)', text)
    if numbers:
        return numbers[-1]
    
    return None


class Evaluator:
    """评估器"""
    
    def __init__(self):
        """初始化评估器"""
        logger.info("Evaluator initialized")
    
    def evaluate_batch(
        self,
        predictions: List[Dict[str, Any]],
        ground_truths: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        批量评估
        
        Args:
            predictions: 预测结果列表
            ground_truths: 真实答案列表
            
        Returns:
            评估指标
        """
        assert len(predictions) == len(ground_truths), "Length mismatch"
        
        results = []
        correct = 0
        total = len(predictions)
        
        for pred, gt in zip(predictions, ground_truths):
            # 提取预测答案
            pred_text = pred.get('generated_text', '')
            pred_answer = extract_answer(pred_text)
            
            # 真实答案
            gt_answer = str(gt.get('answer', ''))
            
            # 判断正确性
            is_correct = pred_answer == gt_answer
            if is_correct:
                correct += 1
            
            results.append({
                "id": gt.get('id', ''),
                "depth": gt.get('depth', 0),
                "predicted": pred_answer,
                "ground_truth": gt_answer,
                "correct": is_correct,
                "generated_text": pred_text
            })
        
        accuracy = correct / total if total > 0 else 0.0
        
        logger.info(f"Accuracy: {accuracy:.4f} ({correct}/{total})")
        
        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "results": results
        }
    
    def evaluate_by_depth(
        self,
        predictions: List[Dict[str, Any]],
        ground_truths: List[Dict[str, Any]]
    ) -> Dict[int, Dict[str, Any]]:
        """
        按深度分别评估
        
        Args:
            predictions: 预测结果列表
            ground_truths: 真实答案列表
            
        Returns:
            {depth: metrics} 字典
        """
        # 按深度分组
        depth_groups = {}
        
        for pred, gt in zip(predictions, ground_truths):
            depth = gt.get('depth', 0)
            
            if depth not in depth_groups:
                depth_groups[depth] = {"predictions": [], "ground_truths": []}
            
            depth_groups[depth]["predictions"].append(pred)
            depth_groups[depth]["ground_truths"].append(gt)
        
        # 对每个深度进行评估
        depth_results = {}
        
        for depth, data in sorted(depth_groups.items()):
            metrics = self.evaluate_batch(
                data["predictions"],
                data["ground_truths"]
            )
            depth_results[depth] = metrics
            logger.info(f"Depth {depth}: Accuracy = {metrics['accuracy']:.4f}")
        
        return depth_results
    
    def compute_depth_wall_metrics(
        self,
        depth_results: Dict[int, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        计算深度墙相关指标
        
        Args:
            depth_results: 按深度的评估结果
            
        Returns:
            深度墙指标
        """
        depths = sorted(depth_results.keys())
        accuracies = [depth_results[d]['accuracy'] for d in depths]
        
        # 寻找"深度墙"：准确率首次下降超过20%的点
        wall_depth = None
        for i in range(1, len(accuracies)):
            if accuracies[i] < accuracies[i-1] - 0.2:
                wall_depth = depths[i]
                break
        
        # 计算准确率下降率
        if len(accuracies) > 1:
            decay_rate = (accuracies[0] - accuracies[-1]) / len(accuracies)
        else:
            decay_rate = 0.0
        
        return {
            "depths": depths,
            "accuracies": accuracies,
            "wall_depth": wall_depth,
            "decay_rate": decay_rate,
            "max_accuracy": max(accuracies) if accuracies else 0.0,
            "min_accuracy": min(accuracies) if accuracies else 0.0
        }

