#!/usr/bin/env bash
#SBATCH -J emo_src
#SBATCH -A MASCOLO-SL2-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/%x_%j.out
# 【sbatch 提交】训练情感源模型（IEMOCAP）。
# 从代码目录提交： cd $CODE && sbatch csd3/sub_emotion.sh   （日志落到 $CODE/outputs）
set -e
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
source ~/.bashrc 2>/dev/null || true
source ~/projects/vector-merging/csd3/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1   # 计算节点无网，读预下载缓存

python "$CODE/scripts/01_prep_data.py" --dataset iemocap --audio_dir "$IEMOCAP_DIR" \
       --label_txt "$IEMOCAP_LABEL" --out "$DATA_ROOT/emotion_iemocap.csv"
python "$CODE/scripts/02_train_emotion.py" --csv "$DATA_ROOT/emotion_iemocap.csv" \
       --base microsoft/wavlm-large --out "$OUTPUTS/emo_wavlm" --epochs 12
echo "情感源已训好 -> $OUTPUTS/emo_wavlm"
