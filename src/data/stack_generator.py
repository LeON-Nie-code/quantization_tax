"""
堆栈模拟任务数据生成器
用于生成可控深度的推理任务
"""

import random
import json
from typing import List, Dict, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StackDataGenerator:
    """
    堆栈操作数据生成器
    生成形如: Push 5 -> Push 3 -> Add -> ... 的多步推理任务
    """
    
    OPERATIONS = {
        "add": {"symbol": "+", "arity": 2, "name": "Add"},
        "subtract": {"symbol": "-", "arity": 2, "name": "Subtract"},
        "multiply": {"symbol": "*", "arity": 2, "name": "Multiply"},
        "duplicate": {"symbol": "DUP", "arity": 1, "name": "Duplicate"},
        "swap": {"symbol": "SWAP", "arity": 2, "name": "Swap"},
    }
    
    def __init__(self, seed: int = 42, num_range: tuple = (1, 20)):
        """
        初始化数据生成器
        
        Args:
            seed: 随机种子
            num_range: 数字范围 (min, max)
        """
        self.seed = seed
        self.num_range = num_range
        random.seed(seed)
        logger.info(f"StackDataGenerator initialized with seed={seed}, num_range={num_range}")
    
    def generate_dataset(
        self,
        depth_list: List[int],
        samples_per_depth: int,
        output_path: str = None
    ) -> List[Dict[str, Any]]:
        """
        生成完整数据集
        
        Args:
            depth_list: 深度列表，如 [2, 4, 6, 8, 10, 15, 20]
            samples_per_depth: 每个深度生成的样本数
            output_path: 输出文件路径（可选）
            
        Returns:
            数据集列表
        """
        dataset = []
        
        for depth in depth_list:
            logger.info(f"Generating {samples_per_depth} samples for depth={depth}")
            for i in range(samples_per_depth):
                sample = self._generate_single_sample(depth, sample_id=f"{depth}_{i}")
                dataset.append(sample)
        
        logger.info(f"Generated {len(dataset)} total samples")
        
        # 保存到文件
        if output_path:
            self._save_dataset(dataset, output_path)
        
        return dataset
    
    def _generate_single_sample(self, depth: int, sample_id: str) -> Dict[str, Any]:
        """
        生成单个样本
        
        Args:
            depth: 推理深度（步骤数）
            sample_id: 样本ID
            
        Returns:
            样本字典
        """
        instructions = []
        stack = []
        
        # 生成指令序列
        step = 0
        while step < depth:
            # 前两步必须是Push，确保堆栈有足够元素
            if len(stack) < 2:
                op = "push"
            else:
                # 随机选择操作
                op = random.choice(["push", "add", "subtract", "multiply", "duplicate"])
            
            if op == "push":
                num = random.randint(*self.num_range)
                instructions.append(f"Push {num}")
                stack.append(num)
            
            elif op == "add" and len(stack) >= 2:
                b = stack.pop()
                a = stack.pop()
                result = a + b
                instructions.append("Add")
                stack.append(result)
            
            elif op == "subtract" and len(stack) >= 2:
                b = stack.pop()
                a = stack.pop()
                result = a - b
                instructions.append("Subtract")
                stack.append(result)
            
            elif op == "multiply" and len(stack) >= 2:
                b = stack.pop()
                a = stack.pop()
                result = a * b
                instructions.append("Multiply")
                stack.append(result)
            
            elif op == "duplicate" and len(stack) >= 1:
                top = stack[-1]
                instructions.append("Duplicate")
                stack.append(top)
            
            else:
                # 如果无法执行操作，push一个新数
                num = random.randint(*self.num_range)
                instructions.append(f"Push {num}")
                stack.append(num)
            
            step += 1
        
        # 生成prompt
        prompt = self._format_prompt(instructions)
        
        # 正确答案是栈顶元素
        answer = stack[-1] if stack else 0
        
        return {
            "id": sample_id,
            "depth": depth,
            "instructions": instructions,
            "prompt": prompt,
            "answer": answer,
            "stack_trace": stack.copy()
        }
    
    def _format_prompt(self, instructions: List[str]) -> str:
        """
        格式化提示词
        
        Args:
            instructions: 指令列表
            
        Returns:
            格式化的prompt
        """
        prompt = (
            "Consider a stack of numbers. Execute the following instructions step by step "
            "and tell me the top number at the end.\n\n"
            "Instructions:\n"
        )
        
        for i, inst in enumerate(instructions, 1):
            prompt += f"{i}. {inst}\n"
        
        prompt += "\nWhat is the number at the top of the stack? "
        prompt += "Think step by step and provide your final answer in the format: #### <number>\n"
        
        return prompt
    
    def _save_dataset(self, dataset: List[Dict], output_path: str):
        """保存数据集到文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存为JSONL格式
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in dataset:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        logger.info(f"Dataset saved to {output_path}")
        
        # 同时保存一份人类可读的版本
        readable_path = output_path.with_suffix('.txt')
        with open(readable_path, 'w', encoding='utf-8') as f:
            for sample in dataset[:5]:  # 只保存前5个样本
                f.write(f"{'='*80}\n")
                f.write(f"Sample ID: {sample['id']}\n")
                f.write(f"Depth: {sample['depth']}\n")
                f.write(f"\n{sample['prompt']}\n")
                f.write(f"\nAnswer: {sample['answer']}\n")
                f.write(f"{'='*80}\n\n")
        
        logger.info(f"Readable samples saved to {readable_path}")


class ChainReasoningGenerator:
    """
    逻辑链推理任务生成器
    生成形如: A->B, B->C, C->D, ... 的推理链
    """
    
    def __init__(self, seed: int = 42):
        """初始化生成器"""
        self.seed = seed
        random.seed(seed)
        
        # 可用的实体
        self.entities = [
            "Alice", "Bob", "Charlie", "David", "Emma", "Frank",
            "Grace", "Henry", "Iris", "Jack", "Kate", "Leo",
            "Mary", "Nathan", "Olivia", "Peter", "Quinn", "Rachel"
        ]
    
    def generate_dataset(
        self,
        depth_list: List[int],
        samples_per_depth: int,
        output_path: str = None
    ) -> List[Dict[str, Any]]:
        """生成逻辑链数据集"""
        dataset = []
        
        for depth in depth_list:
            logger.info(f"Generating {samples_per_depth} chain reasoning samples for depth={depth}")
            for i in range(samples_per_depth):
                sample = self._generate_chain(depth, sample_id=f"chain_{depth}_{i}")
                dataset.append(sample)
        
        if output_path:
            self._save_dataset(dataset, output_path)
        
        return dataset
    
    def _generate_chain(self, depth: int, sample_id: str) -> Dict[str, Any]:
        """生成单个逻辑链"""
        # 随机选择实体
        entities = random.sample(self.entities, depth + 1)
        
        # 构建逻辑链
        premises = []
        for i in range(depth):
            premises.append(f"{entities[i]} is taller than {entities[i+1]}")
        
        # 生成prompt
        prompt = "Given the following facts:\n"
        for i, premise in enumerate(premises, 1):
            prompt += f"{i}. {premise}\n"
        
        question = f"\nQuestion: Is {entities[0]} taller than {entities[-1]}?"
        prompt += question
        prompt += "\nThink step by step and answer with 'Yes' or 'No'.\n"
        
        return {
            "id": sample_id,
            "depth": depth,
            "premises": premises,
            "prompt": prompt,
            "answer": "Yes",
            "question_entities": (entities[0], entities[-1])
        }
    
    def _save_dataset(self, dataset: List[Dict], output_path: str):
        """保存数据集"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for sample in dataset:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        logger.info(f"Chain reasoning dataset saved to {output_path}")

