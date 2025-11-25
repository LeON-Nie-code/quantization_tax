# The Quantization Tax: Unveiling the Critical Depth Limit of Large Language Models

## 项目简介

本项目旨在研究量化对大语言模型（LLM）多步推理能力的影响，特别是揭示"深度墙"（Depth Wall）现象：量化模型在推理步数超过某个临界点后，准确率会出现断崖式下降。

## 核心研究问题

1. **深度墙是否存在？** 量化模型在多少步推理后会出现性能突变？
2. **机制是什么？** 这是权重量化还是KV Cache量化导致的？
3. **不同量化方法的表现？** SOTA方法（AWQ, GPTQ）能否缓解这个问题？
4. **规模效应？** 更大的模型是否有更高的深度极限？

## 项目结构

```
quantization_tax/
├── src/                    # 源代码
│   ├── models/            # 模型加载和量化
│   ├── data/              # 数据生成和加载
│   ├── inference/         # 推理引擎
│   ├── evaluation/        # 评估和分析
│   └── utils/             # 工具函数
├── configs/               # 实验配置
├── data/                  # 数据集
│   ├── synthetic/         # 合成数据
│   └── real/              # 真实数据（GSM8K等）
├── experiments/           # 实验脚本
├── outputs/               # 实验结果
│   ├── models/            # 量化模型
│   ├── results/           # 推理结果
│   └── analysis/          # 分析结果
├── notebooks/             # Jupyter notebooks
└── doc/                   # 文档
```

## 快速开始

### 方式 1: 使用 UV（推荐，快 5-10 倍）

```bash
# 安装 uv（如果还没安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 创建虚拟环境并安装依赖
uv venv
source .venv/bin/activate  # Linux/macOS
uv pip install -e .

# 或者使用一键安装脚本
bash setup.sh
```

### 方式 2: 使用传统 pip

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

**为什么推荐 UV？**
- ⚡ 安装速度快 5-10 倍
- 🔄 更好的依赖解析
- 🛠️ 现代化工具
- ✅ 完全兼容 pip

详细说明请查看 [UV 配置指南](doc/SETUP_UV.md)

### 2. 下载模型

```bash
python scripts/download_models.py
```

### 3. 生成合成数据

```bash
python experiments/generate_data.py --depth_range 2,4,6,8,10,15,20,25 --samples_per_depth 100
```

### 4. 运行实验

```bash
python experiments/run_depth_probing.py --config configs/baseline.yaml
```

## 实验阶段

### 阶段一：环境与模型准备 (Week 1)
- [x] 项目结构搭建
- [ ] 模型下载（Llama-3.1-8B, Qwen-2.5-7B）
- [ ] 量化工具测试

### 阶段二：数据合成与生成 (Week 1.5)
- [ ] 堆栈模拟数据生成
- [ ] GSM8K数据处理

### 阶段三：实验执行与指标监控 (Week 2)
- [ ] 推理循环实现
- [ ] Hidden States分析
- [ ] 深度墙探测

### 阶段四：论文撰写与包装 (Week 3)
- [ ] 图表生成
- [ ] 论文撰写

## 引用

如果本项目对你有帮助，请引用：

```
@article{quantization_tax_2025,
  title={The Quantization Tax: Unveiling the Critical Depth Limit of Large Language Models},
  author={Your Name},
  year={2025}
}
```

