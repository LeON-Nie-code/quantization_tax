"""
模型加载器 - 支持多种量化方法
"""

from enum import Enum
from typing import Optional, Dict, Any
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    BitsAndBytesConfig,
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuantizationMethod(Enum):
    """支持的量化方法"""
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    NF4 = "nf4"
    AWQ_4BIT = "awq_4bit"
    GPTQ_4BIT = "gptq_4bit"


class ModelLoader:
    """统一的模型加载接口"""
    
    SUPPORTED_MODELS = {
        "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
        "qwen-2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
        "qwen-2.5-math-7b": "Qwen/Qwen2.5-Math-7B-Instruct",
        "qwen3-1.7b": "/home/nla/.cache/modelscope/hub/models/Qwen/Qwen3-1.7B",
    }
    
    def __init__(self, device: str = "auto"):
        """
        初始化模型加载器
        
        Args:
            device: 设备，"auto", "cuda", "cpu"
        """
        self.device = device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"ModelLoader initialized with device: {self.device}")
    
    def load_model(
        self,
        model_name: str,
        quantization_method: QuantizationMethod = QuantizationMethod.FP16,
        **kwargs
    ) -> tuple:
        """
        加载模型和tokenizer
        
        Args:
            model_name: 模型名称（简短名、完整HF路径或本地路径）
            quantization_method: 量化方法
            **kwargs: 其他参数
            
        Returns:
            (model, tokenizer) tuple
        """
        # 解析模型路径
        # 支持：简短名、HF路径、本地绝对路径
        if model_name.startswith('/') or model_name.startswith('./'):
            # 本地路径
            model_path = model_name
        else:
            # 简短名或HF路径
            model_path = self.SUPPORTED_MODELS.get(model_name, model_name)
        
        logger.info(f"Loading model: {model_path}")
        logger.info(f"Quantization method: {quantization_method.value}")
        
        # 加载tokenizer
        tokenizer = None
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                padding_side="left"
            )
        except (AttributeError, TypeError, ValueError) as e:
            logger.warning(f"Failed to load tokenizer with trust_remote_code=True: {e}")
            
            try:
                logger.info("Retrying tokenizer load without trust_remote_code...")
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=False,
                    padding_side="left"
                )
            except Exception as e2:
                logger.warning(f"Failed to load tokenizer without trust_remote_code: {e2}")
                
                try:
                    logger.info("Retrying tokenizer load with use_fast=False...")
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_path,
                        use_fast=False,
                        padding_side="left"
                    )
                except Exception as e3:
                     logger.warning(f"Standard loading failed: {e3}. Trying direct PreTrainedTokenizerFast...")
                     from transformers import PreTrainedTokenizerFast
                     try:
                         tokenizer = PreTrainedTokenizerFast(
                             tokenizer_file=f"{model_path}/tokenizer.json",
                             padding_side="left"
                         )
                         # 尝试设置 EOS token
                         if not tokenizer.eos_token:
                            vocab = tokenizer.get_vocab()
                            if "<|eot_id|>" in vocab:
                                tokenizer.eos_token = "<|eot_id|>"
                            elif "<|end_of_text|>" in vocab:
                                tokenizer.eos_token = "<|end_of_text|>"
                         
                         # 设置 PAD token
                         if not tokenizer.pad_token and tokenizer.eos_token:
                             tokenizer.pad_token = tokenizer.eos_token
                             
                     except Exception as e4:
                         logger.error(f"All attempts failed. Last: {e4}")
                         raise
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        # 针对 Llama 3 的特殊处理
        # 确保 pad_token_id 是正确的 (通常是 128001 <|end_of_text|>)
        if "llama-3" in model_path.lower() or "Llama-3" in model_path:
             try:
                 # 检查 <|end_of_text|>
                 if hasattr(tokenizer, "convert_tokens_to_ids"):
                     eot_id = tokenizer.convert_tokens_to_ids("<|end_of_text|>")
                     if isinstance(eot_id, int):
                         tokenizer.pad_token = "<|end_of_text|>"
                         tokenizer.pad_token_id = eot_id
             except:
                 pass
        
        # 根据量化方法加载模型
        if quantization_method == QuantizationMethod.FP16:
            model = self._load_fp16(model_path, **kwargs)
        elif quantization_method == QuantizationMethod.BF16:
            model = self._load_bf16(model_path, **kwargs)
        elif quantization_method == QuantizationMethod.INT8:
            model = self._load_int8(model_path, **kwargs)
        elif quantization_method == QuantizationMethod.NF4:
            model = self._load_nf4(model_path, **kwargs)
        elif quantization_method == QuantizationMethod.AWQ_4BIT:
            model = self._load_awq(model_path, **kwargs)
        elif quantization_method == QuantizationMethod.GPTQ_4BIT:
            model = self._load_gptq(model_path, **kwargs)
        else:
            raise ValueError(f"Unsupported quantization method: {quantization_method}")
        
        # 设置为评估模式
        model.eval()
        
        logger.info(f"Model loaded successfully. Memory footprint: {self._get_model_size(model):.2f} MB")
        
        return model, tokenizer
    
    def _load_fp16(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """加载FP16模型 (如果支持BF16则使用BF16)"""
        # 检查是否支持BF16
        dtype = torch.float16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
            logger.info("BF16 is supported, using torch.bfloat16 instead of torch.float16")
            
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **kwargs
        )
        if self.device == "cpu":
            model = model.to(self.device)
        return model
    
    def _load_bf16(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """加载BF16模型"""
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **kwargs
        )
        if self.device == "cpu":
            model = model.to(self.device)
        return model
    
    def _load_int8(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """使用bitsandbytes加载INT8模型"""
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **kwargs
        )
        return model
    
    def _load_nf4(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """使用bitsandbytes加载NF4模型"""
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
            **kwargs
        )
        return model
    
    def _load_awq(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """加载AWQ量化模型"""
        try:
            from awq import AutoAWQForCausalLM
            
            # 检查是否是已经量化的模型
            if "-AWQ" in model_path or "awq" in model_path.lower():
                model = AutoAWQForCausalLM.from_quantized(
                    model_path,
                    fuse_layers=True,
                    trust_remote_code=True,
                    safetensors=True,
                )
            else:
                logger.warning(
                    f"Model {model_path} is not an AWQ-quantized model. "
                    "AWQ quantization requires pre-quantized weights or quantization calibration. "
                    "Falling back to NF4."
                )
                return self._load_nf4(model_path, **kwargs)
            
            return model
        except ImportError:
            logger.error("AutoAWQ not installed. Install with: pip install autoawq")
            raise
    
    def _load_gptq(self, model_path: str, **kwargs) -> AutoModelForCausalLM:
        """加载GPTQ量化模型"""
        try:
            from auto_gptq import AutoGPTQForCausalLM
            
            # 检查是否是已经量化的模型
            if "-GPTQ" in model_path or "gptq" in model_path.lower():
                model = AutoGPTQForCausalLM.from_quantized(
                    model_path,
                    device=self.device,
                    use_safetensors=True,
                    trust_remote_code=True,
                )
            else:
                logger.warning(
                    f"Model {model_path} is not a GPTQ-quantized model. "
                    "GPTQ quantization requires pre-quantized weights or quantization calibration. "
                    "Falling back to NF4."
                )
                return self._load_nf4(model_path, **kwargs)
            
            return model
        except ImportError:
            logger.error("AutoGPTQ not installed. Install with: pip install auto-gptq")
            raise
    
    def _get_model_size(self, model) -> float:
        """计算模型大小（MB）"""
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        size_mb = (param_size + buffer_size) / 1024**2
        return size_mb

