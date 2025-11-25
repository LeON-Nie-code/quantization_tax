"""
推理引擎
支持批量推理和hidden states收集
"""

import torch
from typing import List, Dict, Any, Optional
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferenceEngine:
    """推理引擎"""
    
    def __init__(
        self,
        model,
        tokenizer,
        device: str = "auto",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        collect_hidden_states: bool = False
    ):
        """
        初始化推理引擎
        
        Args:
            model: 语言模型
            tokenizer: tokenizer
            device: 设备
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: nucleus sampling参数
            collect_hidden_states: 是否收集hidden states
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.collect_hidden_states = collect_hidden_states
        
        logger.info(f"InferenceEngine initialized on {self.device}")
    
    def generate(
        self,
        prompts: List[str],
        batch_size: int = 1,
        return_hidden_states: bool = None
    ) -> List[Dict[str, Any]]:
        """
        批量生成
        
        Args:
            prompts: prompt列表
            batch_size: 批次大小
            return_hidden_states: 是否返回hidden states
            
        Returns:
            生成结果列表
        """
        if return_hidden_states is None:
            return_hidden_states = self.collect_hidden_states
        
        results = []
        
        for i in tqdm(range(0, len(prompts), batch_size), desc="Inference"):
            batch_prompts = prompts[i:i + batch_size]
            batch_results = self._generate_batch(
                batch_prompts,
                return_hidden_states=return_hidden_states
            )
            results.extend(batch_results)
        
        return results
    
    def _generate_batch(
        self,
        prompts: List[str],
        return_hidden_states: bool = False
    ) -> List[Dict[str, Any]]:
        """
        单批次生成
        
        Args:
            prompts: prompt列表
            return_hidden_states: 是否返回hidden states
            
        Returns:
            生成结果
        """
        # Tokenize
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )
        
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True if self.temperature > 0 else False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                output_hidden_states=return_hidden_states,
                return_dict_in_generate=return_hidden_states
            )
        
        # Decode
        if return_hidden_states:
            generated_ids = outputs.sequences
        else:
            generated_ids = outputs
        
        # 只保留新生成的部分
        input_lengths = inputs['input_ids'].shape[1]
        generated_ids = generated_ids[:, input_lengths:]
        
        generated_texts = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )
        
        # 构建结果
        results = []
        for i, text in enumerate(generated_texts):
            result = {
                "prompt": prompts[i],
                "generated_text": text,
                "full_text": prompts[i] + text
            }
            
            if return_hidden_states:
                # 收集hidden states（如果需要）
                # 注意：这会消耗大量内存
                result["has_hidden_states"] = True
            
            results.append(result)
        
        return results
    
    def generate_with_hidden_states_comparison(
        self,
        prompt: str,
        reference_model,
        reference_tokenizer
    ) -> Dict[str, Any]:
        """
        生成并比较两个模型的hidden states
        用于深度墙分析
        
        Args:
            prompt: 输入prompt
            reference_model: 参考模型（通常是FP16）
            reference_tokenizer: 参考模型的tokenizer
            
        Returns:
            包含相似度分析的结果
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )
        
        ref_inputs = reference_tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )
        
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            ref_inputs = {k: v.to(self.device) for k, v in ref_inputs.items()}
        
        # Forward pass with hidden states
        with torch.no_grad():
            # 当前模型（量化）
            outputs = self.model(
                **inputs,
                output_hidden_states=True
            )
            
            # 参考模型（FP16）
            ref_outputs = reference_model(
                **ref_inputs,
                output_hidden_states=True
            )
        
        # 计算相似度
        similarities = self._compute_hidden_states_similarity(
            outputs.hidden_states,
            ref_outputs.hidden_states
        )
        
        return {
            "prompt": prompt,
            "similarities": similarities,
            "num_layers": len(outputs.hidden_states)
        }
    
    def _compute_hidden_states_similarity(
        self,
        hidden_states_1,
        hidden_states_2
    ) -> Dict[str, Any]:
        """
        计算两组hidden states的相似度
        
        Args:
            hidden_states_1: 模型1的hidden states
            hidden_states_2: 模型2的hidden states
            
        Returns:
            相似度字典
        """
        from torch.nn.functional import cosine_similarity
        
        layer_similarities = []
        
        # 对每一层计算余弦相似度
        for h1, h2 in zip(hidden_states_1, hidden_states_2):
            # h1, h2 shape: (batch_size, seq_len, hidden_dim)
            # 计算最后一个token的相似度
            last_token_h1 = h1[:, -1, :]  # (batch_size, hidden_dim)
            last_token_h2 = h2[:, -1, :]
            
            # 余弦相似度
            sim = cosine_similarity(last_token_h1, last_token_h2, dim=-1)
            layer_similarities.append(sim.item())
        
        return {
            "per_layer": layer_similarities,
            "mean": sum(layer_similarities) / len(layer_similarities),
            "final_layer": layer_similarities[-1]
        }

