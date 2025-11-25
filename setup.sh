#!/bin/bash
# 快速环境配置脚本

set -e

echo "================================"
echo "The Quantization Tax - 环境配置"
echo "================================"
echo ""

# 检测是否安装了 uv
if command -v uv &> /dev/null; then
    echo "✓ 检测到 uv，将使用 uv 安装（更快）"
    USE_UV=true
else
    echo "⚠ 未检测到 uv，将使用 pip 安装"
    echo "提示：安装 uv 可以加速 5-10 倍："
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo ""
    USE_UV=false
fi

# 询问是否继续
read -p "是否继续安装依赖？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "取消安装"
    exit 0
fi

echo ""
echo "开始安装..."
echo ""

# 创建必要的目录
echo "创建项目目录..."
mkdir -p data/synthetic data/real outputs/models outputs/results outputs/analysis notebooks

if [ "$USE_UV" = true ]; then
    # 使用 uv 安装
    echo "使用 uv 创建虚拟环境..."
    uv venv --allow-existing
    
    echo "安装依赖（使用 uv）..."
    uv pip install -e .
    
    echo ""
    echo "✓ 安装完成（使用 uv）"
    echo ""
    echo "激活虚拟环境："
    echo "  source .venv/bin/activate"
    echo ""
    echo "或者直接使用 uv run："
    echo "  uv run python scripts/quick_test.py"
else
    # 使用 pip 安装
    if [ ! -d "venv" ]; then
        echo "创建虚拟环境..."
        python3 -m venv venv
    fi
    
    echo "激活虚拟环境..."
    source venv/bin/activate
    
    echo "升级 pip..."
    pip install --upgrade pip
    
    echo "安装依赖（使用 pip）..."
    pip install -r requirements.txt
    
    echo ""
    echo "✓ 安装完成（使用 pip）"
    echo ""
    echo "激活虚拟环境："
    echo "  source venv/bin/activate"
fi

echo ""
echo "================================"
echo "下一步："
echo "================================"
echo "1. 激活虚拟环境"
if [ "$USE_UV" = true ]; then
    echo "   source .venv/bin/activate"
else
    echo "   source venv/bin/activate"
fi
echo ""
echo "2. 验证环境"
echo "   python scripts/quick_test.py"
echo ""
echo "3. 生成数据"
echo "   make data"
echo ""
echo "4. 运行实验"
echo "   make run-baseline"
echo ""
echo "详细文档："
echo "  - 快速开始: QUICKSTART.md"
echo "  - UV 配置: doc/SETUP_UV.md"
echo "  - 使用指南: doc/USAGE.md"
echo "================================"

