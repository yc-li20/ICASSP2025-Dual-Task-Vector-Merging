#!/usr/bin/env bash
#SBATCH -J emo_src
#SBATCH -A MASCOLO-SL2-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# 【sbatch 提交】训练情感源模型。
# 用法（在 $PROJ 下）：
#   sbatch csd3/sub_emotion.sh ravdess   # 冒烟：用 RAVDESS
#   sbatch csd3/sub_emotion.sh iemocap   # 正式：用 IEMOCAP
set -e
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
source ~/.bashrc 2>/dev/null || true
source csd3/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1   # 计算节点无网，读预下载的缓存

DS=${1:-iemocap}
if [ "$DS" = "iemocap" ]; then
    python scripts/01_prep_data.py --dataset iemocap --audio_dir "$IEMOCAP_DIR" \
           --label_txt "$IEMOCAP_LABEL" --out "$DATA_ROOT/emotion_iemocap.csv"
    CSV="$DATA_ROOT/emotion_iemocap.csv"; EP=12
else
    python scripts/01_prep_data.py --dataset ravdess --audio_dir "$RAVDESS_DIR" \
           --out "$DATA_ROOT/emotion_ravdess.csv"
    CSV="$DATA_ROOT/emotion_ravdess.csv"; EP=10
fi
python scripts/02_train_emotion.py --csv "$CSV" --base microsoft/wavlm-large \
       --out ckpt/emo_wavlm --epochs $EP
echo "情感源已训好 -> ckpt/emo_wavlm"
