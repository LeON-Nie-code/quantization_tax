"""
Hidden States分析器
用于深度墙的物理证据收集
"""

import torch
import numpy as np
from typing import Dict, List, Any, Tuple
import logging
from torch.nn.functional import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HiddenStatesAnalyzer:
    """Hidden States分析器"""
    
    def __init__(self, device: str = "auto"):
        """
        初始化分析器
        
        Args:
            device: 设备
        """
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        logger.info(f"HiddenStatesAnalyzer initialized on {self.device}")
    
    def compare_models(
        self,
        model_fp16,
        model_quantized,
        tokenizer,
        prompts: List[str],
        max_new_tokens: int = 50
    ) -> List[Dict[str, Any]]:
        """
        比较两个模型的hidden states
        
        Args:
            model_fp16: FP16参考模型
            model_quantized: 量化模型
            tokenizer: tokenizer
            prompts: prompt列表
            max_new_tokens: 最大生成token数
            
        Returns:
            分析结果列表
        """
        results = []
        
        for prompt in prompts:
            result = self._compare_single_prompt(
                model_fp16,
                model_quantized,
                tokenizer,
                prompt,
                max_new_tokens
            )
            results.append(result)
        
        return results
    
    def _compare_single_prompt(
        self,
        model_fp16,
        model_quantized,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 50
    ) -> Dict[str, Any]:
        """
        比较单个prompt的hidden states
        
        Args:
            model_fp16: FP16模型
            model_quantized: 量化模型
            tokenizer: tokenizer
            prompt: prompt
            max_new_tokens: 最大生成token数
            
        Returns:
            分析结果
        """
        # Tokenize
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        )
        
        if self.device != "cpu":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # 逐步生成并收集hidden states
        token_similarities = []
        generated_tokens_fp16 = []
        generated_tokens_quant = []
        
        input_ids_fp16 = inputs['input_ids'].clone()
        input_ids_quant = inputs['input_ids'].clone()
        
        with torch.no_grad():
            for step in range(max_new_tokens):
                # FP16模型前向传播
                outputs_fp16 = model_fp16(
                    input_ids=input_ids_fp16,
                    output_hidden_states=True
                )
                
                # 量化模型前向传播
                outputs_quant = model_quantized(
                    input_ids=input_ids_quant,
                    output_hidden_states=True
                )
                
                # 计算相似度
                sim = self._compute_layer_similarity(
                    outputs_fp16.hidden_states,
                    outputs_quant.hidden_states
                )
                token_similarities.append(sim)
                
                # 获取下一个token
                next_token_fp16 = outputs_fp16.logits[:, -1, :].argmax(dim=-1)
                next_token_quant = outputs_quant.logits[:, -1, :].argmax(dim=-1)
                
                generated_tokens_fp16.append(next_token_fp16.item())
                generated_tokens_quant.append(next_token_quant.item())
                
                # 更新input_ids
                input_ids_fp16 = torch.cat([input_ids_fp16, next_token_fp16.unsqueeze(0)], dim=-1)
                input_ids_quant = torch.cat([input_ids_quant, next_token_quant.unsqueeze(0)], dim=-1)
                
                # 如果遇到EOS token，停止
                if next_token_fp16.item() == tokenizer.eos_token_id or \
                   next_token_quant.item() == tokenizer.eos_token_id:
                    break
        
        # 解码生成的文本
        text_fp16 = tokenizer.decode(generated_tokens_fp16, skip_special_tokens=True)
        text_quant = tokenizer.decode(generated_tokens_quant, skip_special_tokens=True)
        
        # 寻找divergence点
        divergence_step = self._find_divergence_point(token_similarities)
        
        return {
            "prompt": prompt,
            "token_similarities": token_similarities,
            "generated_text_fp16": text_fp16,
            "generated_text_quant": text_quant,
            "divergence_step": divergence_step,
            "generated_tokens_fp16": generated_tokens_fp16,
            "generated_tokens_quant": generated_tokens_quant
        }
    
    def _compute_layer_similarity(
        self,
        hidden_states_fp16,
        hidden_states_quant
    ) -> Dict[str, Any]:
        """
        计算层级相似度
        
        Args:
            hidden_states_fp16: FP16模型的hidden states
            hidden_states_quant: 量化模型的hidden states
            
        Returns:
            相似度字典
        """
        layer_sims = []
        
        for h_fp16, h_quant in zip(hidden_states_fp16, hidden_states_quant):
            # 取最后一个token的hidden state
            last_fp16 = h_fp16[:, -1, :]  # (batch_size, hidden_dim)
            last_quant = h_quant[:, -1, :]
            
            # 余弦相似度
            sim = cosine_similarity(last_fp16, last_quant, dim=-1).item()
            layer_sims.append(sim)
        
        return {
            "per_layer": layer_sims,
            "mean": np.mean(layer_sims),
            "final_layer": layer_sims[-1],
            "std": np.std(layer_sims)
        }
    
    def _find_divergence_point(
        self,
        token_similarities: List[Dict[str, Any]],
        threshold: float = 0.9
    ) -> int:
        """
        寻找divergence点（相似度首次低于阈值的位置）
        
        Args:
            token_similarities: token级别的相似度列表
            threshold: 阈值
            
        Returns:
            divergence步数（-1表示未发现）
        """
        for i, sim in enumerate(token_similarities):
            if sim['final_layer'] < threshold:
                return i
        
        return -1
    
    def aggregate_results(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        聚合多个样本的分析结果
        
        Args:
            results: 分析结果列表
            
        Returns:
            聚合的统计信息
        """
        divergence_steps = [r['divergence_step'] for r in results if r['divergence_step'] != -1]
        
        all_similarities = []
        for r in results:
            for sim in r['token_similarities']:
                all_similarities.append(sim['final_layer'])
        
        return {
            "num_samples": len(results),
            "divergence_rate": len(divergence_steps) / len(results) if results else 0.0,
            "mean_divergence_step": np.mean(divergence_steps) if divergence_steps else None,
            "std_divergence_step": np.std(divergence_steps) if divergence_steps else None,
            "mean_similarity": np.mean(all_similarities) if all_similarities else None,
            "std_similarity": np.std(all_similarities) if all_similarities else None
        }

