#!/usr/bin/env bash
#SBATCH -J extract_tv
#SBATCH -A MASCOLO-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
# 【sbatch 提交】提取 task vectors 并校验主干。用法： sbatch csd3/sub_extract.sh
set -e
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
source ~/.bashrc 2>/dev/null || true
source csd3/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1

python scripts/03_extract_task_vectors.py \
  --base microsoft/wavlm-large \
  --emo ckpt/emo_wavlm \
  --asr patrickvonplaten/wavlm-libri-clean-100h-large \
  --out ckpt/task_vectors.pt
echo "查看上面日志里 Emotion / ASR 是否都是 ✅"
