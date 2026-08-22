#!/usr/bin/env bash
# 【在登录节点运行】把所有需要的 HuggingFace 模型预先下载到 HF_HOME 缓存。
# 关键：CSD3 计算节点(gpu-q-*)通常没有外网，作业里 from_pretrained 会连不上。
#       在登录节点先下好，作业里就直接读缓存。
# 用法： cd $PROJ && bash csd3/01_prefetch.sh
set -e
source "$(dirname "$0")/env.sh"
source ~/.bashrc 2>/dev/null || true
conda activate "$CONDA_ENV"

python - <<'PY'
import os
from transformers import AutoModel, AutoFeatureExtractor, AutoModelForCTC, AutoModelForAudioClassification
MODELS = [
    ("microsoft/wavlm-large", "base"),
    ("patrickvonplaten/wavlm-libri-clean-100h-large", "ctc"),
    # 情感源是你自己训的(在集群本地)，不用下；若临时想用 Zahra99 做冒烟，取消下一行注释
    # ("Zahra99/wavlm-large-finetuned-iemocap", "cls"),
]
for name, kind in MODELS:
    print("下载", name)
    AutoFeatureExtractor.from_pretrained(name)
    if kind=="ctc":   AutoModelForCTC.from_pretrained(name)
    elif kind=="cls": AutoModelForAudioClassification.from_pretrained(name)
    else:             AutoModel.from_pretrained(name)
print("全部模型已缓存到", os.environ.get("HF_HOME"))
PY

echo "==> 预下载完成。以后作业里设 HF_HUB_OFFLINE=1 即可离线读缓存。"
