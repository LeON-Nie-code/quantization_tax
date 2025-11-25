# 快速开始指南

## 环境搭建

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**注意事项：**
- 确保有足够的磁盘空间（至少50GB，用于存储模型）
- 如果有GPU，确保安装了正确的CUDA版本
- 对于量化工具（AWQ, GPTQ），可能需要额外的编译步骤

### 2. 验证环境

```bash
python scripts/quick_test.py
```

## 数据生成

### 生成堆栈模拟数据

```bash
python experiments/generate_data.py \
    --data_type stack \
    --depth_range 2,4,6,8,10,15,20,25 \
    --samples_per_depth 100 \
    --output data/synthetic/stack_baseline.jsonl
```

### 生成逻辑链数据

```bash
python experiments/generate_data.py \
    --data_type chain \
    --depth_range 2,4,6,8,10 \
    --samples_per_depth 100 \
    --output data/synthetic/chain_baseline.jsonl
```

## 模型下载

### 下载单个模型

```bash
python scripts/download_models.py --model llama-3.1-8b
```

### 下载所有模型

```bash
python scripts/download_models.py --model all
```

**可用模型：**
- `llama-3.1-8b`: Llama-3.1-8B-Instruct
- `qwen-2.5-7b`: Qwen2.5-7B-Instruct
- `qwen-2.5-math-7b`: Qwen2.5-Math-7B-Instruct

## 运行实验

### Baseline实验（单模型，多量化方法）

```bash
python experiments/run_depth_probing.py --config configs/baseline.yaml
```

这将：
1. 加载Llama-3.1-8B模型的FP16, INT8, NF4版本
2. 在堆栈模拟任务上运行推理
3. 评估不同深度的准确率
4. 生成可视化图表

### 完整实验（多模型，多量化方法）

```bash
python experiments/run_depth_probing.py --config configs/full_experiment.yaml
```

## Hidden States分析

```bash
python experiments/analyze_hidden_states.py \
    --config configs/full_experiment.yaml \
    --num_samples 20
```

这将：
1. 比较FP16和量化模型的hidden states
2. 计算逐层相似度
3. 寻找divergence点（深度墙的物理证据）

## 查看结果

结果保存在 `outputs/results/` 目录：

```
outputs/results/baseline/
├── llama-3.1-8b_fp16.json      # 详细结果
├── llama-3.1-8b_int8.json
├── llama-3.1-8b_nf4.json
├── summary.json                 # 汇总结果
└── fig1_accuracy_by_depth.png  # 可视化
```

### 结果文件格式

```json
{
  "model": "llama-3.1-8b",
  "quantization": "fp16",
  "overall": {
    "accuracy": 0.85,
    "correct": 850,
    "total": 1000
  },
  "by_depth": {
    "2": {"accuracy": 0.98, ...},
    "4": {"accuracy": 0.95, ...},
    "6": {"accuracy": 0.85, ...},
    ...
  },
  "depth_wall": {
    "wall_depth": 8,
    "decay_rate": 0.02,
    ...
  }
}
```

## 自定义实验

### 创建配置文件

复制 `configs/baseline.yaml` 并修改：

```yaml
experiment:
  name: "my_experiment"
  output_dir: "outputs/results/my_experiment"

model:
  name: "qwen-2.5-7b"
  quantization_methods: ["fp16", "nf4"]

data:
  depth_list: [2, 4, 6, 8, 10]
  samples_per_depth: 50
```

### 运行自定义实验

```bash
python experiments/run_depth_probing.py --config configs/my_experiment.yaml
```

## 常见问题

### 1. 显存不足

**问题：** `CUDA out of memory`

**解决方案：**
- 使用更小的批次大小：在配置文件中设置 `inference.batch_size: 1`
- 使用量化模型（INT8或NF4）
- 减少 `max_new_tokens`

### 2. 模型下载慢

**问题：** HuggingFace下载速度慢

**解决方案：**
- 使用镜像：设置环境变量 `export HF_ENDPOINT=https://hf-mirror.com`
- 使用代理
- 手动下载后放到HuggingFace缓存目录

### 3. 量化工具安装失败

**问题：** AutoAWQ或AutoGPTQ安装失败

**解决方案：**
- 确保CUDA版本匹配
- 使用预编译的wheel：`pip install autoawq -f https://...`
- 或者只使用bitsandbytes（更容易安装）

## 下一步

1. **扩展数据集：** 添加更多任务类型（算术、逻辑等）
2. **测试更多模型：** 添加70B或更大的模型
3. **深度分析：** 运行hidden states分析，寻找深度墙的物理证据
4. **真实任务：** 在GSM8K等真实数据集上验证

## 联系

如有问题，请查看：
- 项目文档：`doc/`
- Issues
- 论文roadmap：`doc/roadmap.md`

