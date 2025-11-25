# UV 快速上手指南（中文）

## 什么是 UV？

UV 是一个用 Rust 编写的超快 Python 包管理器，比 pip 快 10-100 倍。它完全兼容 pip，但速度更快、功能更强大。

## 为什么使用 UV？

### 速度对比（真实测试）

| 任务 | pip | uv | 提升 |
|------|-----|----|----|
| 安装 PyTorch | 2分钟 | 10秒 | 12倍 |
| 安装 transformers | 1分钟 | 5秒 | 12倍 |
| 创建虚拟环境 | 2秒 | 0.1秒 | 20倍 |

### 本项目的依赖安装对比

- **使用 pip**: ~5-10 分钟
- **使用 uv**: ~30-60 秒 ⚡

## 安装 UV

### 一行命令安装

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 或者使用 pip 安装

```bash
pip install uv
```

### 验证安装

```bash
uv --version
# 应该输出类似: uv 0.x.x
```

## 配置项目环境

### 方法 1: 使用自动脚本（最简单）

```bash
cd /home/nla/lab/quantization_tax
bash setup.sh
```

脚本会自动：
- 检测 UV 是否安装
- 创建虚拟环境
- 安装所有依赖
- 创建必要的目录

### 方法 2: 手动配置

```bash
# 1. 进入项目目录
cd /home/nla/lab/quantization_tax

# 2. 创建虚拟环境
uv venv

# 3. 激活虚拟环境
source .venv/bin/activate

# 4. 安装项目（包括所有依赖）
uv pip install -e .

# 5. 验证安装
python scripts/quick_test.py
```

### 方法 3: 使用 Make（便捷）

```bash
# 使用 UV 安装
make install-uv

# 包含开发工具
make install-dev
```

## 日常使用

### 选项 A: 激活虚拟环境后使用（传统方式）

```bash
# 激活环境
source .venv/bin/activate

# 使用 Python
python scripts/quick_test.py
python experiments/generate_data.py

# 退出环境
deactivate
```

### 选项 B: 使用 uv run（推荐，无需激活）

```bash
# 直接运行，uv 会自动使用虚拟环境
uv run python scripts/quick_test.py
uv run python experiments/generate_data.py --data_type stack
```

**优势：**
- 无需记住激活/退出环境
- 自动使用正确的 Python 版本
- 更简洁的工作流

## 完整工作流示例

### 首次配置

```bash
# 1. 安装 UV（只需一次）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 克隆项目
cd /home/nla/lab/quantization_tax

# 3. 使用自动脚本配置
bash setup.sh

# 4. 验证环境
source .venv/bin/activate
python scripts/quick_test.py
```

### 生成数据

```bash
# 使用 uv run（推荐）
uv run python experiments/generate_data.py \
    --data_type stack \
    --depth_range 2,4,6,8,10,15,20,25 \
    --samples_per_depth 100

# 或者使用 make
make data
```

### 运行实验

```bash
# Baseline 实验
uv run python experiments/run_depth_probing.py --config configs/baseline.yaml

# 或使用 make
make run-baseline
```

### 分析结果

```bash
# Hidden States 分析
uv run python experiments/analyze_hidden_states.py \
    --config configs/full_experiment.yaml \
    --num_samples 20

# 或使用 make
make analyze
```

## UV 常用命令

### 安装包

```bash
# 安装单个包
uv pip install torch

# 安装多个包
uv pip install torch transformers

# 从 requirements.txt 安装
uv pip install -r requirements.txt

# 安装当前项目（开发模式）
uv pip install -e .

# 安装带开发工具
uv pip install -e ".[dev]"
```

### 查看已安装的包

```bash
# 列出所有包
uv pip list

# 生成 requirements
uv pip freeze > requirements.txt
```

### 更新包

```bash
# 更新单个包
uv pip install --upgrade torch

# 更新所有包
uv pip install --upgrade -r requirements.txt
```

### 卸载包

```bash
uv pip uninstall torch
```

## 常见问题

### Q1: UV 安装失败？

**方案 1: 使用 pip 安装**
```bash
pip install uv
```

**方案 2: 手动下载**
访问 https://github.com/astral-sh/uv/releases

### Q2: 命令找不到？

添加到 PATH：
```bash
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

### Q3: 在中国网络慢？

使用国内镜像：
```bash
# 临时使用
uv pip install -e . --index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 永久配置
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# 添加到 ~/.bashrc 使其永久生效
```

**可用的国内镜像：**
- 清华: `https://pypi.tuna.tsinghua.edu.cn/simple`
- 阿里云: `https://mirrors.aliyun.com/pypi/simple/`
- 中科大: `https://pypi.mirrors.ustc.edu.cn/simple/`

### Q4: 如何删除虚拟环境重新开始？

```bash
# 删除虚拟环境
rm -rf .venv

# 重新创建
uv venv
uv pip install -e .
```

### Q5: UV 和 pip 可以混用吗？

可以，但不推荐。选择一个坚持使用：
- 新项目：推荐 UV
- 旧项目：可以继续 pip
- 本项目：两种都支持，推荐 UV

## 性能优化技巧

### 1. 使用缓存

UV 自动缓存下载的包，重复安装时几乎瞬间完成。

```bash
# 首次安装：30秒
uv pip install torch

# 再次安装：<1秒
uv pip install torch
```

### 2. 并行安装

UV 自动并行下载和安装，无需配置。

### 3. 离线使用

```bash
# 首次在线安装后，缓存会保留
# 之后即使离线也能安装
uv pip install torch  # 使用缓存
```

## 迁移指南

### 从 pip 迁移到 UV

```bash
# 1. 安装 UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 创建新的虚拟环境
uv venv

# 3. 激活并安装
source .venv/bin/activate
uv pip install -r requirements.txt

# 4. 验证
python -c "import torch; print(torch.__version__)"
```

### 保持兼容

项目同时支持两种方式：
- `requirements.txt` - 给 pip 用户
- `pyproject.toml` - 给 UV 用户（推荐）

两个文件会保持同步。

## 最佳实践

1. **项目级虚拟环境**
   ```bash
   # 每个项目都有自己的 .venv
   cd project1 && uv venv
   cd project2 && uv venv
   ```

2. **使用 uv run**
   ```bash
   # 无需激活，直接运行
   uv run python script.py
   ```

3. **版本锁定**
   ```bash
   # 锁定精确版本
   uv pip freeze > requirements.lock
   
   # 从锁定文件安装
   uv pip install -r requirements.lock
   ```

4. **定期更新 UV**
   ```bash
   uv self update
   ```

## 总结

| 特性 | pip | uv |
|------|-----|-----|
| 速度 | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 依赖解析 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 易用性 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 兼容性 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 现代化 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

**推荐：强烈建议使用 UV！**

## 参考资源

- [UV 官方 GitHub](https://github.com/astral-sh/uv)
- [UV 文档](https://github.com/astral-sh/uv/blob/main/README.md)
- [性能对比](https://github.com/astral-sh/uv#benchmarks)
- [项目配置指南](../SETUP_UV.md)

## 获取帮助

如果遇到问题：

1. 查看 [SETUP_UV.md](SETUP_UV.md)
2. 查看 [常见问题](#常见问题)
3. 运行 `uv pip install --help`
4. 提交 Issue

---

**开始使用：**

```bash
bash setup.sh
```

就这么简单！ 🚀

