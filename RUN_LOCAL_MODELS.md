# 本地模型测试指南

本文档说明如何使用本地模型路径测试 Llama-3.1-8B 和 Qwen3-8B 模型。

## 已配置的本地模型

项目已配置以下本地模型路径：

1. **Llama-3.1-8B-Instruct**: `/data0/models/Llama-3.1-8B-Instruct`
2. **Qwen3-8B**: `/data0/models/qwen3-8b`

## 配置文件

已更新以下配置文件：

- `configs/baseline.yaml` - 使用 Llama-3.1-8B 本地模型
- `configs/full_experiment.yaml` - 使用两个本地模型进行完整实验
- `configs/test_models.yaml` - 快速测试配置（新建）

## 运行步骤

### 1. 快速测试（推荐先运行）

快速测试配置使用较少的样本和深度，验证模型是否能正常加载和运行：

```bash
# 生成测试数据
python experiments/generate_data.py --config configs/test_models.yaml

# 运行快速测试
python experiments/run_depth_probing.py --config configs/test_models.yaml
```

**测试参数：**
- 深度: [2, 4, 6, 8]
- 每个深度样本数: 10
- 量化方法: fp16（仅测试基础精度）
- 预计运行时间: 5-10分钟

### 2. 单模型基线测试

测试单个模型（Llama-3.1-8B）的不同量化方法：

```bash
# 生成基线数据
python experiments/generate_data.py --config configs/baseline.yaml

# 运行基线实验
python experiments/run_depth_probing.py --config configs/baseline.yaml
```

**实验参数：**
- 模型: Llama-3.1-8B-Instruct
- 深度: [2, 4, 6, 8, 10, 15, 20, 25]
- 每个深度样本数: 100
- 量化方法: fp16, int8, nf4
- 预计运行时间: 30-60分钟

### 3. 完整实验

测试两个模型的所有量化方法：

```bash
# 生成完整数据
python experiments/generate_data.py --config configs/full_experiment.yaml

# 运行完整实验
python experiments/run_depth_probing.py --config configs/full_experiment.yaml
```

**实验参数：**
- 模型: Llama-3.1-8B + Qwen3-8B
- 深度: [2, 4, 6, 8, 10, 12, 15, 20, 25]
- 每个深度样本数: 100
- 量化方法: fp16, int8, nf4
- 预计运行时间: 1-2小时

## 输出结果

结果将保存在以下目录：

```
outputs/results/
├── test/              # 快速测试结果
├── baseline/          # 基线实验结果
└── full/              # 完整实验结果
```

每个目录包含：
- `{model}_{quant_method}.json` - 单个实验的详细结果
- `summary.json` - 所有实验的汇总结果
- `accuracy_by_depth.png` - 准确率随深度变化图
- 其他可视化图表

## 查看结果

运行完成后，可以查看：

```bash
# 查看汇总结果
cat outputs/results/test/summary.json

# 查看可视化图表
ls outputs/results/test/*.png
```

## 故障排查

### 模型加载失败

如果遇到模型加载错误，检查：

1. **路径是否正确**：
```bash
ls -la /data0/models/Llama-3.1-8B-Instruct
ls -la /data0/models/qwen3-8b
```

2. **模型文件是否完整**：
```bash
# 检查是否包含必要的文件
ls /data0/models/Llama-3.1-8B-Instruct/ | grep -E "(model|config|tokenizer)"
ls /data0/models/qwen3-8b/ | grep -E "(model|config|tokenizer)"
```

3. **CUDA内存是否充足**：
```bash
nvidia-smi
```

### 内存不足

如果遇到CUDA内存不足：

1. 修改配置文件，减少 `batch_size`
2. 只测试量化方法（如只测试 nf4）
3. 减少 `samples_per_depth`

## 自定义配置

如需修改模型路径或实验参数，编辑对应的配置文件：

```bash
# 编辑快速测试配置
vim configs/test_models.yaml

# 编辑基线配置
vim configs/baseline.yaml

# 编辑完整实验配置
vim configs/full_experiment.yaml
```

## 监控实验进度

实验运行时会输出详细日志：

```
================================================================================
Running: /data0/models/Llama-3.1-8B-Instruct | fp16
================================================================================

Loading model...
Model loaded successfully. Memory footprint: 15234.56 MB
Loading data...
Initializing inference engine...
Running inference on 40 samples...
Inference completed in 45.23s
Evaluating results...

Overall Accuracy: 0.8750
Depth Wall: 8
```

## 后续分析

完成实验后，可以使用分析脚本进行深入分析：

```bash
# 比较不同量化方法
python analysis/compare_quantization.py --results outputs/results/full/summary.json

# 分析深度墙效应
python analysis/analyze_depth_wall.py --results outputs/results/full/summary.json
```

