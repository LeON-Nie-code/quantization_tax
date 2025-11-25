# UV 命令速查表

## 🚀 快速开始

```bash
# 安装 UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 本项目一键配置
bash setup.sh
```

## 📦 基本命令

### 创建和激活环境

```bash
# 创建虚拟环境
uv venv

# 激活环境
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 退出环境
deactivate
```

### 安装包

```bash
# 从 requirements.txt
uv pip install -r requirements.txt

# 从 pyproject.toml（推荐）
uv pip install -e .
uv pip install -e ".[dev]"       # 包含开发依赖

# 单个包
uv pip install torch
uv pip install torch transformers accelerate

# 指定版本
uv pip install torch==2.0.0
```

### 管理包

```bash
# 列出已安装的包
uv pip list
uv pip freeze

# 更新包
uv pip install --upgrade torch
uv pip install --upgrade -r requirements.txt

# 卸载包
uv pip uninstall torch
```

## 🎯 本项目常用命令

### 使用 uv run（无需激活环境）

```bash
# 验证环境
uv run python scripts/quick_test.py

# 生成数据
uv run python experiments/generate_data.py \
    --data_type stack \
    --depth_range 2,4,6,8,10,15,20,25 \
    --samples_per_depth 100

# 运行实验
uv run python experiments/run_depth_probing.py --config configs/baseline.yaml

# 分析结果
uv run python experiments/analyze_hidden_states.py --config configs/full_experiment.yaml
```

### 使用 Make

```bash
make install-uv        # 安装依赖
make install-dev       # 安装开发依赖
make test             # 运行测试
make data             # 生成数据
make run-baseline     # 运行基线实验
make run-full         # 运行完整实验
make analyze          # 分析 Hidden States
```

## 🛠️ 进阶用法

### 虚拟环境管理

```bash
# 指定 Python 版本
uv venv --python 3.10
uv venv --python 3.11

# 在特定目录创建环境
uv venv path/to/venv

# 重新创建环境
rm -rf .venv && uv venv
```

### 依赖管理

```bash
# 导出依赖
uv pip freeze > requirements.txt
uv pip freeze > requirements.lock    # 精确版本锁定

# 从锁定文件安装
uv pip install -r requirements.lock

# 安装本地包
uv pip install -e /path/to/package
```

### 缓存管理

```bash
# 查看缓存位置
uv cache dir

# 清理缓存
uv cache clean
```

## 🌏 中国用户专属

### 使用国内镜像

```bash
# 方式 1: 临时使用
uv pip install -e . --index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 方式 2: 环境变量（推荐）
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
uv pip install -e .

# 方式 3: 永久配置
echo 'export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple' >> ~/.bashrc
source ~/.bashrc
```

### 可用镜像

```bash
# 清华大学
https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里云
https://mirrors.aliyun.com/pypi/simple/

# 中国科技大学
https://pypi.mirrors.ustc.edu.cn/simple/

# 豆瓣
https://pypi.douban.com/simple/
```

## ⚡ 性能技巧

### 并行安装（自动）

UV 自动并行下载和安装，无需配置。

### 使用缓存

```bash
# UV 自动缓存，重复安装极快
uv pip install torch          # 首次: 10s
uv pip install torch          # 再次: <1s
```

### 版本锁定加速

```bash
# 精确版本比版本范围更快
uv pip install torch==2.0.0   # 快
uv pip install torch>=2.0.0   # 慢
```

## 🔧 故障排除

### UV 找不到

```bash
# 添加到 PATH
export PATH="$HOME/.cargo/bin:$PATH"
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc
```

### 更新 UV

```bash
uv self update
```

### 网络问题

```bash
# 使用代理
export HTTP_PROXY=http://proxy.example.com:8080
export HTTPS_PROXY=http://proxy.example.com:8080

# 使用镜像
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

### 权限错误

```bash
# 不要使用 sudo
# UV 会自动管理用户级缓存
```

### 依赖冲突

```bash
# 清理缓存重试
uv cache clean
uv pip install -e .

# 或重建环境
rm -rf .venv
uv venv
uv pip install -e .
```

## 📊 速度对比

| 操作 | pip | uv | 提升 |
|------|-----|----|----|
| 创建环境 | 2s | 0.1s | 20x ⚡ |
| 安装 torch | 120s | 10s | 12x ⚡ |
| 安装 transformers | 60s | 5s | 12x ⚡ |
| 安装本项目全部依赖 | 600s | 45s | 13x ⚡ |

## 💡 最佳实践

1. **使用 uv run 代替激活环境**
   ```bash
   uv run python script.py    # ✅ 推荐
   source .venv/bin/activate  # ⚠️ 可用但繁琐
   ```

2. **使用 pyproject.toml 管理依赖**
   ```bash
   uv pip install -e .        # ✅ 现代方式
   pip install -r requirements.txt  # ⚠️ 传统方式
   ```

3. **锁定版本用于生产**
   ```bash
   uv pip freeze > requirements.lock
   uv pip install -r requirements.lock
   ```

4. **定期更新**
   ```bash
   uv self update             # 更新 UV
   uv pip install --upgrade -r requirements.txt  # 更新依赖
   ```

## 📚 对比表

| 功能 | pip | uv |
|------|-----|-----|
| 安装速度 | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| 依赖解析 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 缓存机制 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 错误提示 | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 兼容性 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 学习成本 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

## 🔗 资源链接

- [UV GitHub](https://github.com/astral-sh/uv)
- [完整文档](doc/SETUP_UV.md)
- [中文快速开始](doc/UV_QUICKSTART_CN.md)
- [项目 README](README.md)

## 🆘 获取帮助

```bash
# UV 帮助
uv --help
uv pip --help
uv pip install --help

# 查看版本
uv --version
```

---

**保存此文件以便随时查阅！** 📌

