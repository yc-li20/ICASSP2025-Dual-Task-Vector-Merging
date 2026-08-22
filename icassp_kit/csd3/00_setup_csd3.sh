#!/usr/bin/env bash
# 【在登录节点运行】一次性建 conda 环境并装依赖。登录节点有网，能下东西。
# 用法： cd $PROJ && bash csd3/00_setup_csd3.sh
set -e
source "$(dirname "$0")/env.sh"

# 载入 conda（CSD3 上 miniconda 的初始化，通常 .bashrc 已配好；没配就手动 source）
source ~/.bashrc 2>/dev/null || true

# 建环境（Python 3.10）
conda create -y -n "$CONDA_ENV" python=3.10 || echo "环境可能已存在，继续"
conda activate "$CONDA_ENV"

# 系统依赖：ffmpeg 用 conda
conda install -y -c conda-forge ffmpeg

# GPU 版 torch：CUDA 12.1（A100 可用，和你 chao 环境同档）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 其余 Python 库
pip install "transformers>=4.44" "peft>=0.11" datasets soundfile librosa \
            scikit-learn pandas numpy matplotlib seaborn tqdm accelerate

echo ""
echo "==> 完成。注意：这里在登录节点，torch.cuda.is_available() 会是 False，正常。"
echo "==> 下一步在登录节点跑 csd3/01_prefetch.sh 把模型下到 HF 缓存（计算节点没网）。"
