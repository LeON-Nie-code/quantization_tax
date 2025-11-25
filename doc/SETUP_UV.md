# 使用 UV 配置环境

[uv](https://github.com/astral-sh/uv) 是一个极快的 Python 包管理器，由 Rust 编写，比传统的 pip 快 10-100 倍。

## 安装 UV

### Linux/macOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 或使用 pip 安装

```bash
pip install uv
```

### 验证安装

```bash
uv --version
```

## 使用 UV 配置项目环境

### 方法 1：使用 UV 创建虚拟环境（推荐）

```bash
# 进入项目目录
cd /home/nla/lab/quantization_tax

# 创建虚拟环境
uv venv

# 激活虚拟环境
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\Scripts\activate

# 安装依赖
uv pip install -r requirements.txt

# 或者使用 pyproject.toml（推荐）
uv pip install -e .

# 安装开发依赖
uv pip install -e ".[dev]"
```

### 方法 2：直接使用 UV 运行（无需激活虚拟环境）

```bash
# UV 会自动创建和管理虚拟环境
uv pip install -r requirements.txt

# 使用 uv run 运行脚本（自动使用虚拟环境）
uv run python scripts/quick_test.py
uv run python experiments/generate_data.py --help
```

### 方法 3：使用 UV sync（最新功能）

```bash
# 如果你有 pyproject.toml，可以直接同步
uv sync

# 这会创建虚拟环境并安装所有依赖
```

## 快速开始

### 1. 一键安装所有依赖

```bash
# 安装核心依赖
uv pip install -e .

# 或者使用 requirements.txt
uv pip install -r requirements.txt
```

### 2. 验证环境

```bash
# 激活虚拟环境后
python scripts/quick_test.py

# 或者使用 uv run（无需激活）
uv run python scripts/quick_test.py
```

### 3. 生成数据

```bash
uv run python experiments/generate_data.py \
    --data_type stack \
    --depth_range 2,4,6,8,10,15,20,25 \
    --samples_per_depth 100 \
    --output data/synthetic/stack_baseline.jsonl
```

### 4. 运行实验

```bash
uv run python experiments/run_depth_probing.py --config configs/baseline.yaml
```

## UV 的优势

### 速度对比

| 操作 | pip | uv | 加速比 |
|------|-----|----|----|
| 安装 torch | ~60s | ~5s | 12x |
| 安装 transformers | ~40s | ~3s | 13x |
| 创建虚拟环境 | ~2s | ~0.1s | 20x |

### 主要特性

1. **极快的速度**
   - 并行下载和安装
   - 高效的缓存机制
   - Rust 实现，性能优异

2. **兼容性好**
   - 完全兼容 pip
   - 支持 requirements.txt
   - 支持 pyproject.toml

3. **现代化**
   - 更好的依赖解析
   - 自动虚拟环境管理
   - 清晰的错误信息

## 常用命令

### 安装包

```bash
# 安装单个包
uv pip install torch

# 安装多个包
uv pip install torch transformers accelerate

# 从 requirements.txt 安装
uv pip install -r requirements.txt

# 从 pyproject.toml 安装
uv pip install -e .
uv pip install -e ".[dev]"  # 包含开发依赖
```

### 管理虚拟环境

```bash
# 创建虚拟环境
uv venv

# 创建指定 Python 版本的虚拟环境
uv venv --python 3.10

# 删除虚拟环境
rm -rf .venv
```

### 列出已安装的包

```bash
uv pip list
uv pip freeze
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

## 项目工作流

### 开发流程

```bash
# 1. 克隆项目
git clone <repo-url>
cd quantization_tax

# 2. 使用 uv 创建环境
uv venv

# 3. 激活环境
source .venv/bin/activate

# 4. 安装依赖
uv pip install -e ".[dev]"

# 5. 验证环境
python scripts/quick_test.py

# 6. 开始开发
# ...
```

### 每日使用

```bash
# 方式 1: 激活虚拟环境后使用
source .venv/bin/activate
python experiments/generate_data.py

# 方式 2: 使用 uv run（推荐，无需激活）
uv run python experiments/generate_data.py
uv run python experiments/run_depth_probing.py --config configs/baseline.yaml
```

## 更新 Makefile 以支持 UV

我们已经更新了 Makefile，你可以使用：

```bash
# 使用 uv 安装（如果可用）
make install-uv

# 其他命令保持不变
make test
make data
make run-baseline
```

## 故障排除

### 问题 1: uv 找不到

**解决：**
```bash
# 重新安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或添加到 PATH
export PATH="$HOME/.cargo/bin:$PATH"
```

### 问题 2: 权限错误

**解决：**
```bash
# 不要使用 sudo
# uv 会自动管理用户级缓存
```

### 问题 3: 网络问题

**解决：**
```bash
# 使用镜像（如果在中国）
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
# 或
export UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
```

## 配置文件

### pyproject.toml

项目已经包含了 `pyproject.toml` 文件，定义了所有依赖。你可以查看和修改：

```bash
cat pyproject.toml
```

### requirements.txt

我们保留了 `requirements.txt` 以保持向后兼容。你可以根据需要使用任一方式。

## 与传统 pip 的对比

### 传统方式 (pip)

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**时间：** ~5-10 分钟（取决于网络）

### UV 方式

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**时间：** ~30-60 秒

**加速：** 5-10x 更快！

## 最佳实践

1. **使用 pyproject.toml**
   - 更现代的依赖管理方式
   - 一个文件管理所有配置

2. **使用 uv run**
   - 无需手动激活虚拟环境
   - 自动使用正确的环境

3. **定期更新**
   ```bash
   # 更新 uv 本身
   uv self update
   
   # 更新项目依赖
   uv pip install --upgrade -r requirements.txt
   ```

4. **版本锁定**
   ```bash
   # 生成精确的依赖版本
   uv pip freeze > requirements.lock
   
   # 从锁定文件安装
   uv pip install -r requirements.lock
   ```

## 参考资源

- [UV 官方文档](https://github.com/astral-sh/uv)
- [UV vs pip 性能对比](https://github.com/astral-sh/uv#benchmarks)
- [pyproject.toml 规范](https://packaging.python.org/en/latest/specifications/pyproject-toml/)

## 总结

使用 UV 的优势：
- ✅ **极快的安装速度**（5-10x 加速）
- ✅ **更好的依赖解析**
- ✅ **现代化的工具**
- ✅ **完全兼容 pip**
- ✅ **零学习成本**（命令几乎相同）

推荐所有新项目使用 UV！

