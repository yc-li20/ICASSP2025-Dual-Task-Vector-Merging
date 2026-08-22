#!/usr/bin/env bash
#SBATCH -J extract_tv
#SBATCH -A MASCOLO-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=outputs/%x_%j.out
# 【sbatch 提交】提取 task vectors + 校验主干。
# 从代码目录提交： cd $CODE && sbatch csd3/sub_extract.sh
set -e
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
source ~/.bashrc 2>/dev/null || true
source ~/projects/vector-merging/csd3/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1

python "$CODE/scripts/03_extract_task_vectors.py" \
  --base microsoft/wavlm-large \
  --emo "$OUTPUTS/emo_wavlm" \
  --asr patrickvonplaten/wavlm-libri-clean-100h-large \
  --out "$OUTPUTS/task_vectors.pt"
echo "查看上面日志里 Emotion / ASR 是否都是 ✅"
