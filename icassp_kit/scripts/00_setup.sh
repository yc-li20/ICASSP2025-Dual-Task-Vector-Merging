#!/usr/bin/env bash
# 步骤0：一次性环境安装。在有 GPU、有网(能访问 HuggingFace)的机器上运行。
# 用法： bash scripts/00_setup.sh
set -e

# 建议用 conda 或 venv，避免污染系统 python
python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install "torch>=2.2" torchaudio --index-url https://download.pytorch.org/whl/cu121 || pip install "torch>=2.2" torchaudio
pip install "transformers>=4.44" "peft>=0.11" datasets soundfile librosa scikit-learn pandas numpy matplotlib seaborn tqdm accelerate

echo ""
echo "==> 环境就绪。以后每次开工前先执行： source .venv/bin/activate"
echo "==> 测试能否访问 HuggingFace："
python - <<'PY'
from transformers import AutoConfig
c = AutoConfig.from_pretrained("microsoft/wavlm-large")
print("OK: wavlm-large 可访问, 层数 =", c.num_hidden_layers, " hidden =", c.hidden_size)
PY
