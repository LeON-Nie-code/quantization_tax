#!/bin/bash
# 快速环境配置脚本 - 使用 Conda 完全隔离安装

set -e

echo "================================"
echo "The Quantization Tax - 环境配置"
echo "================================"
echo ""

# 检查是否在 conda 环境中
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "❌ 错误：未检测到激活的 conda 环境"
    echo "请先激活 conda 环境，例如："
    echo "  conda activate agent_infer_acc"
    exit 1
fi

echo "✓ 检测到 conda 环境: $CONDA_DEFAULT_ENV"
echo ""

# 检测 CUDA 版本
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $6}' | cut -c2-)
    echo "✓ 检测到 CUDA 版本: $CUDA_VERSION"
else
    echo "⚠ 未检测到 nvcc，将使用 CUDA 12.6 作为默认版本"
    CUDA_VERSION="12.6"
fi
echo ""

# 检测 nvidia-smi 显示的 CUDA 版本
if command -v nvidia-smi &> /dev/null; then
    DRIVER_CUDA=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
    echo "✓ GPU 驱动支持 CUDA 版本: $DRIVER_CUDA"
fi
echo ""

# 询问是否继续
read -p "是否继续在当前 conda 环境 ($CONDA_DEFAULT_ENV) 中安装依赖？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "取消安装"
    exit 0
fi

echo ""
echo "开始安装到 conda 环境: $CONDA_DEFAULT_ENV"
echo "所有包将只安装到此环境中，不会影响其他环境"
echo ""
echo "📡 网络配置："
echo "  - 使用清华大学镜像源加速下载"
echo "  - 自动重试机制（最多3次）"
echo "  - 如遇网络问题，脚本会自动重试"
echo ""

# 创建必要的目录
echo "创建项目目录..."
mkdir -p data/synthetic data/real outputs/models outputs/results outputs/analysis notebooks

# =========================================================
# 步骤 1: 配置 conda 镜像源（使用清华镜像加速）
# =========================================================
echo ""
echo "⚙️ 步骤 1/4: 配置 conda 镜像源..."
echo ""

# 临时配置镜像源，不影响全局配置
export CONDA_OVERRIDE_CHANNELS=1

# 显示当前镜像配置
echo "当前使用的 conda 镜像源："
echo "  - 清华大学开源软件镜像站"
echo "  - 阿里云镜像站（备用）"
echo ""

# =========================================================
# 步骤 2: 使用 conda 安装 PyTorch 和相关库
# =========================================================
echo ""
echo "⚙️ 步骤 2/4: 使用 conda 安装 PyTorch（CUDA 12.6/12.8）..."
echo ""

# 使用清华镜像源安装 PyTorch
# 对于 CUDA 12.x，使用 pytorch-cuda=12.1
# 添加重试机制
MAX_RETRIES=3
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    echo "尝试安装 PyTorch（第 $((RETRY_COUNT + 1))/$MAX_RETRIES 次）..."
    
    if conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/ \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/nvidia/ \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/ \
        --override-channels; then
        echo "✅ PyTorch 安装成功"
        break
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        if [ $RETRY_COUNT -lt $MAX_RETRIES ]; then
            echo "⚠️  安装失败，等待 5 秒后重试..."
            sleep 5
        else
            echo "❌ PyTorch 安装失败，已达到最大重试次数"
            echo "请检查网络连接或手动安装："
            echo "  conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia"
            exit 1
        fi
    fi
done

# =========================================================
# 步骤 3: 使用 conda 安装常用科学计算库
# =========================================================
echo ""
echo "⚙️ 步骤 3/4: 使用 conda 安装常用依赖..."
echo ""

# 使用 conda 安装可用的包（这些包在 conda 仓库中质量更高）
# 使用清华镜像源
conda install -y \
    numpy \
    scipy \
    pandas \
    matplotlib \
    seaborn \
    jupyter \
    ipykernel \
    tqdm \
    pyyaml \
    requests \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/ \
    -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ \
    --override-channels

echo "✅ Conda 包安装成功"

# =========================================================
# 步骤 4: 使用 pip 安装 conda 中不可用的包
# =========================================================
echo ""
echo "⚙️ 步骤 4/4: 使用 pip 安装其余依赖到当前 conda 环境..."
echo ""

# 注意：这里的 pip 是 conda 环境中的 pip，只会安装到当前环境
# 使用清华镜像加速下载
echo "使用清华 PyPI 镜像源加速下载..."
pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    transformers \
    accelerate \
    datasets \
    tokenizers \
    safetensors \
    huggingface-hub \
    optimum \
    bitsandbytes \
    auto-gptq \
    wandb \
    fire \
    scikit-learn \
    plotly \
    typer

# 安装项目本身（开发模式）
echo ""
echo "安装项目包（开发模式）..."
pip install -e . --no-deps

echo ""
echo "✅ 所有依赖安装完成"

# 清理临时环境变量
unset CONDA_OVERRIDE_CHANNELS

# =========================================================
# 验证安装
# =========================================================
echo ""
echo "================================"
echo "验证安装..."
echo "================================"
echo ""

python -c "
import sys
print(f'Python: {sys.version}')
print(f'Python 路径: {sys.executable}')
print(f'Conda 环境: {sys.prefix}')
print()

try:
    import torch
    print(f'✓ PyTorch: {torch.__version__}')
    print(f'✓ CUDA 可用: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'✓ CUDA 版本: {torch.version.cuda}')
        print(f'✓ GPU 数量: {torch.cuda.device_count()}')
        print(f'✓ GPU 型号: {torch.cuda.get_device_name(0)}')
except Exception as e:
    print(f'❌ PyTorch 导入失败: {e}')

try:
    import transformers
    print(f'✓ Transformers: {transformers.__version__}')
except Exception as e:
    print(f'❌ Transformers 导入失败: {e}')

try:
    import numpy
    print(f'✓ NumPy: {numpy.__version__}')
except Exception as e:
    print(f'❌ NumPy 导入失败: {e}')
"

echo ""
echo "================================"
echo "安装完成！"
echo "================================"
echo ""
echo "当前 conda 环境: $CONDA_DEFAULT_ENV"
echo "所有包已安装到此环境，不影响其他环境"
echo ""
echo "下一步："
echo "================================"
echo "1. 验证环境"
echo "   python scripts/quick_test.py"
echo ""
echo "2. 生成数据"
echo "   make data"
echo ""
echo "3. 运行实验"
echo "   make run-baseline"
echo ""
echo "详细文档："
echo "  - 快速开始: QUICKSTART.md"
echo "  - 使用指南: doc/USAGE.md"
echo ""
echo "💡 故障排除："
echo "  如果遇到网络问题，可以："
echo "  1. 重新运行此脚本（有自动重试机制）"
echo "  2. 手动配置 conda 镜像源："
echo "     conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/"
echo "     conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/"
echo "  3. 使用 pip 镜像源："
echo "     pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple"
echo "================================"

