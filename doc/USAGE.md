# 使用指南

## 项目概述

本项目旨在研究量化对大语言模型（LLM）多步推理能力的影响，特别是"深度墙"（Depth Wall）现象。

## 实验流程

### 阶段一：环境准备

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   # 或使用 make
   make install
   ```

2. **验证环境**
   ```bash
   python scripts/quick_test.py
   # 或使用 make
   make test
   ```

3. **下载模型（可选，在运行实验时会自动下载）**
   ```bash
   python scripts/download_models.py --model llama-3.1-8b
   ```

### 阶段二：数据生成

1. **生成堆栈模拟数据**
   ```bash
   python experiments/generate_data.py \
       --data_type stack \
       --depth_range 2,4,6,8,10,15,20,25 \
       --samples_per_depth 100 \
       --output data/synthetic/stack_baseline.jsonl
   ```

   参数说明：
   - `--data_type`: 数据类型 (stack/chain)
   - `--depth_range`: 推理深度列表
   - `--samples_per_depth`: 每个深度的样本数
   - `--output`: 输出文件路径

2. **查看生成的数据**
   ```bash
   head -n 5 data/synthetic/stack_baseline.jsonl
   cat data/synthetic/stack_baseline.txt  # 人类可读版本
   ```

### 阶段三：运行实验

#### Baseline实验

```bash
python experiments/run_depth_probing.py --config configs/baseline.yaml
```

这将运行：
- 模型：Llama-3.1-8B-Instruct
- 量化方法：FP16, INT8, NF4
- 任务：堆栈模拟
- 深度：2, 4, 6, 8, 10, 15, 20, 25

#### 完整实验

```bash
python experiments/run_depth_probing.py --config configs/full_experiment.yaml
```

这将运行：
- 模型：Llama-3.1-8B, Qwen-2.5-7B
- 量化方法：FP16, INT8, NF4
- 更多深度点

### 阶段四：深度分析

#### Hidden States分析

```bash
python experiments/analyze_hidden_states.py \
    --config configs/full_experiment.yaml \
    --num_samples 20
```

这将：
1. 比较FP16和量化模型的hidden states
2. 逐token计算相似度
3. 寻找divergence点
4. 生成可视化

## 配置文件说明

### 基本配置结构

```yaml
experiment:
  name: "实验名称"
  output_dir: "输出目录"

model:
  name: "模型名称"  # llama-3.1-8b, qwen-2.5-7b
  quantization_methods: ["fp16", "int8", "nf4"]

data:
  type: "stack"  # stack or chain
  depth_list: [2, 4, 6, 8, 10]
  samples_per_depth: 100
  data_path: "data/synthetic/xxx.jsonl"

inference:
  batch_size: 1
  max_new_tokens: 512
  temperature: 0.7
```

### 自定义配置

1. 复制baseline配置：
   ```bash
   cp configs/baseline.yaml configs/my_exp.yaml
   ```

2. 修改参数：
   - 模型
   - 量化方法
   - 数据深度
   - 推理参数

3. 运行：
   ```bash
   python experiments/run_depth_probing.py --config configs/my_exp.yaml
   ```

## 结果分析

### 结果文件结构

```
outputs/results/baseline/
├── llama-3.1-8b_fp16.json
├── llama-3.1-8b_int8.json
├── llama-3.1-8b_nf4.json
├── summary.json
└── fig1_accuracy_by_depth.png
```

### 关键指标

1. **整体准确率** (`overall.accuracy`)
   - 所有深度的平均准确率

2. **按深度准确率** (`by_depth[depth].accuracy`)
   - 每个深度的准确率

3. **深度墙** (`depth_wall.wall_depth`)
   - 准确率首次大幅下降的深度

4. **衰减率** (`depth_wall.decay_rate`)
   - 准确率下降的速度

### 可视化

生成的图表：

1. **Figure 1: Accuracy vs Depth**
   - X轴：推理深度
   - Y轴：准确率
   - 多条线：不同量化方法

2. **Figure 2: Hidden States Similarity**
   - X轴：Token位置
   - Y轴：余弦相似度
   - 展示相变（Phase Transition）

## 高级用法

### 1. 批量实验

创建一个脚本运行多个配置：

```bash
#!/bin/bash
for model in llama-3.1-8b qwen-2.5-7b; do
    for quant in fp16 int8 nf4; do
        echo "Running $model with $quant"
        # 动态生成配置或修改配置
        python experiments/run_depth_probing.py --config configs/custom.yaml
    done
done
```

### 2. 添加新的量化方法

在 `src/models/model_loader.py` 中添加：

```python
def _load_my_quant(self, model_path: str, **kwargs):
    # 你的量化方法
    pass
```

### 3. 添加新的任务类型

在 `src/data/` 中创建新的生成器：

```python
class MyTaskGenerator:
    def generate_dataset(self, ...):
        # 生成你的任务数据
        pass
```

### 4. 自定义评估指标

在 `src/evaluation/evaluator.py` 中添加：

```python
def my_metric(self, predictions, ground_truths):
    # 计算你的指标
    pass
```

## 常见任务

### 重新运行单个模型

```bash
python experiments/run_depth_probing.py \
    --config configs/baseline.yaml \
    # 修改配置只包含一个模型
```

### 只生成图表（不重新运行实验）

```python
from src.utils import Visualizer
import json

# 加载结果
with open('outputs/results/baseline/summary.json') as f:
    results = json.load(f)

# 生成图表
viz = Visualizer('outputs/results/baseline')
# ... 调用绘图函数
```

### 导出结果到CSV

```python
import json
import pandas as pd

# 加载结果
with open('outputs/results/baseline/summary.json') as f:
    results = json.load(f)

# 转换为DataFrame
rows = []
for key, result in results.items():
    for depth, metrics in result['by_depth'].items():
        rows.append({
            'model': result['model'],
            'quantization': result['quantization'],
            'depth': depth,
            'accuracy': metrics['accuracy']
        })

df = pd.DataFrame(rows)
df.to_csv('results.csv', index=False)
```

## 故障排除

### 问题1: 显存不足

**症状：** `CUDA out of memory`

**解决：**
1. 减小batch_size到1
2. 使用更激进的量化（NF4）
3. 减少max_new_tokens
4. 使用CPU（慢但可行）

### 问题2: 模型加载失败

**症状：** `Model not found` 或下载失败

**解决：**
1. 检查网络连接
2. 使用镜像：`export HF_ENDPOINT=https://hf-mirror.com`
3. 手动下载模型到缓存目录

### 问题3: 数据生成错误

**症状：** 生成的数据格式不对

**解决：**
1. 检查depth_range格式（逗号分隔，无空格）
2. 确保输出目录存在
3. 查看日志输出

### 问题4: 推理速度慢

**优化：**
1. 使用量化模型
2. 减少样本数（用于测试）
3. 使用更快的GPU
4. 启用Flash Attention（如果支持）

## 下一步

1. **扩展实验**
   - 添加更多模型（70B, 405B）
   - 测试AWQ/GPTQ量化
   - 真实数据集（GSM8K）

2. **深入分析**
   - Logit margin分析
   - Layer-wise相似度
   - Token-level错误分析

3. **论文撰写**
   - 按照 `doc/roadmap.md` 组织结果
   - 生成高质量图表
   - 撰写Discussion部分

## 参考

- 项目文档：`doc/`
- Roadmap：`doc/roadmap.md`
- 研究想法：`doc/idea.md`

