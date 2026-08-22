#!/usr/bin/env bash
#SBATCH -J ad_matrix
#SBATCH -A MASCOLO-SL3-GPU
#SBATCH -p ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%a_%j.out
#SBATCH --array=1-24
# 【sbatch 提交】作业数组：一次投满整个实验矩阵(8 实验 × 3 种子 = 24 个作业)，并行跑。
# 提交前先： bash csd3/gen_exp_list.sh   生成 exp_list.txt(确认行数=24，否则改上面 --array)
# 用法： sbatch csd3/sub_ad_array.sh
# 正式最终跑想用不被抢占的队列：sbatch --account=MASCOLO-SL2-GPU csd3/sub_ad_array.sh
set -e
. /etc/profile.d/modules.sh
module purge
module load rhel8/default-amp
source ~/.bashrc 2>/dev/null || true
source csd3/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" csd3/exp_list.txt)
NAME=$(echo "$LINE" | cut -d'|' -f1)
SEED=$(echo "$LINE" | cut -d'|' -f2)
ARGS=$(echo "$LINE" | cut -d'|' -f3-)
echo "运行 $NAME seed=$SEED args=$ARGS"

python scripts/05_train_ad.py --csv "$DATA_ROOT/adress.csv" --base microsoft/wavlm-large \
  --task_vectors ckpt/task_vectors.pt --seed "$SEED" --out "runs/${NAME}_s${SEED}" $ARGS
