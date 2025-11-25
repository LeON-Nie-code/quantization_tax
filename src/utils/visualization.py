"""
可视化工具
用于生成论文所需的图表
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置seaborn样式
sns.set_style("whitegrid")
sns.set_palette("husl")


class Visualizer:
    """可视化工具"""
    
    def __init__(self, output_dir: str = "outputs/analysis"):
        """
        初始化可视化工具
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Visualizer initialized with output_dir: {output_dir}")
    
    def plot_accuracy_by_depth(
        self,
        depth_results: Dict[str, Dict[int, Dict[str, Any]]],
        save_path: str = None
    ):
        """
        绘制Figure 1: 不同量化方法在不同深度的准确率
        
        Args:
            depth_results: {method_name: {depth: metrics}} 格式
            save_path: 保存路径
        """
        plt.figure(figsize=(10, 6))
        
        for method_name, results in depth_results.items():
            depths = sorted(results.keys())
            accuracies = [results[d]['accuracy'] for d in depths]
            
            plt.plot(depths, accuracies, marker='o', label=method_name, linewidth=2)
        
        plt.xlabel('Reasoning Depth (Steps)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('The Quantization Tax: Accuracy vs. Reasoning Depth', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.ylim(-0.05, 1.05)
        
        if save_path is None:
            save_path = self.output_dir / "fig1_accuracy_by_depth.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Figure 1 saved to {save_path}")
    
    def plot_hidden_states_similarity(
        self,
        similarity_data: Dict[str, Any],
        save_path: str = None
    ):
        """
        绘制Figure 2: Hidden States相似度随token位置变化
        
        Args:
            similarity_data: 相似度数据
            save_path: 保存路径
        """
        plt.figure(figsize=(12, 6))
        
        # 假设similarity_data包含多个样本
        for i, sample in enumerate(similarity_data.get('samples', [])[:5]):
            token_steps = range(len(sample['token_similarities']))
            similarities = [s['final_layer'] for s in sample['token_similarities']]
            
            plt.plot(token_steps, similarities, alpha=0.7, label=f"Sample {i+1}")
        
        plt.axhline(y=0.9, color='r', linestyle='--', label='Threshold (0.9)')
        plt.xlabel('Token Position (Generation Step)', fontsize=12)
        plt.ylabel('Cosine Similarity (FP16 vs. Quantized)', fontsize=12)
        plt.title('Hidden State Divergence: Phase Transition Evidence', fontsize=14, fontweight='bold')
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.ylim(0.5, 1.05)
        
        if save_path is None:
            save_path = self.output_dir / "fig2_hidden_states_similarity.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Figure 2 saved to {save_path}")
    
    def plot_depth_wall_heatmap(
        self,
        results_matrix: np.ndarray,
        methods: List[str],
        depths: List[int],
        save_path: str = None
    ):
        """
        绘制热力图：不同方法在不同深度的准确率
        
        Args:
            results_matrix: 准确率矩阵 (methods x depths)
            methods: 方法名列表
            depths: 深度列表
            save_path: 保存路径
        """
        plt.figure(figsize=(12, 6))
        
        sns.heatmap(
            results_matrix,
            annot=True,
            fmt='.2f',
            cmap='RdYlGn',
            xticklabels=depths,
            yticklabels=methods,
            vmin=0,
            vmax=1,
            cbar_kws={'label': 'Accuracy'}
        )
        
        plt.xlabel('Reasoning Depth', fontsize=12)
        plt.ylabel('Quantization Method', fontsize=12)
        plt.title('Accuracy Heatmap: The Depth Wall Across Methods', fontsize=14, fontweight='bold')
        
        if save_path is None:
            save_path = self.output_dir / "fig_heatmap.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Heatmap saved to {save_path}")
    
    def plot_comparison_bar(
        self,
        method_metrics: Dict[str, float],
        metric_name: str = "Accuracy",
        save_path: str = None
    ):
        """
        绘制柱状图：不同方法的对比
        
        Args:
            method_metrics: {method: value}
            metric_name: 指标名称
            save_path: 保存路径
        """
        plt.figure(figsize=(10, 6))
        
        methods = list(method_metrics.keys())
        values = list(method_metrics.values())
        
        bars = plt.bar(methods, values, color=sns.color_palette("husl", len(methods)))
        
        # 在柱子上标注数值
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2.,
                height,
                f'{height:.3f}',
                ha='center',
                va='bottom'
            )
        
        plt.xlabel('Quantization Method', fontsize=12)
        plt.ylabel(metric_name, fontsize=12)
        plt.title(f'{metric_name} Comparison Across Methods', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, max(values) * 1.15)
        
        if save_path is None:
            save_path = self.output_dir / f"fig_comparison_{metric_name.lower()}.png"
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Comparison bar chart saved to {save_path}")

