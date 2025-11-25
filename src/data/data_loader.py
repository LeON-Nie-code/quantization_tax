"""
数据加载器
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """统一的数据加载接口"""
    
    def __init__(self, data_path: str):
        """
        初始化数据加载器
        
        Args:
            data_path: 数据文件路径
        """
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        logger.info(f"DataLoader initialized with {data_path}")
    
    def load(self, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        加载数据
        
        Args:
            max_samples: 最大样本数（用于测试）
            
        Returns:
            数据列表
        """
        data = []
        
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    sample = json.loads(line)
                    data.append(sample)
                    
                    if max_samples and len(data) >= max_samples:
                        break
        
        logger.info(f"Loaded {len(data)} samples from {self.data_path}")
        return data
    
    def load_by_depth(self, depth: int) -> List[Dict[str, Any]]:
        """
        加载特定深度的数据
        
        Args:
            depth: 推理深度
            
        Returns:
            该深度的数据列表
        """
        all_data = self.load()
        filtered = [sample for sample in all_data if sample.get('depth') == depth]
        logger.info(f"Loaded {len(filtered)} samples with depth={depth}")
        return filtered
    
    def get_depth_distribution(self) -> Dict[int, int]:
        """
        获取深度分布
        
        Returns:
            {depth: count} 字典
        """
        all_data = self.load()
        distribution = {}
        
        for sample in all_data:
            depth = sample.get('depth', 0)
            distribution[depth] = distribution.get(depth, 0) + 1
        
        return distribution

