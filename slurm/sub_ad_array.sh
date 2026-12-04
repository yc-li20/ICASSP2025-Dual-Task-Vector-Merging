#!/bin/bash
#SBATCH -J ad
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH -o logs/ad_%a.out
# One array task per line of slurm/exp_list_<LIST>.txt. Submit from the repository root:
#   bash slurm/gen_exp_list.sh adress
#   sbatch --array=1-$(wc -l < slurm/exp_list_adress.txt) --export=ALL,DSET=adress slurm/sub_ad_array.sh
#   sbatch --array=1-$(wc -l < slurm/exp_list_lowres.txt) --export=ALL,DSET=adresso,LIST=lowres slurm/sub_ad_array.sh
set -e
source slurm/env.sh
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1

DSET=${DSET:-adress}
LIST=${LIST:-$DSET}
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "slurm/exp_list_${LIST}.txt")
RUN=$(echo "$LINE" | cut -d'|' -f1)
FOLD=$(echo "$LINE" | cut -d'|' -f2)
ARGS=$(echo "$LINE" | cut -d'|' -f3-)
PREFIX=$DSET; [ "$LIST" != "$DSET" ] && PREFIX="${DSET}_${LIST}"

python scripts/03_train_ad.py \
    --csv "$DATA/${DSET}.csv" \
    --base facebook/wav2vec2-large-robust \
    --task_vectors "$TASK_VECTORS" \
    --test_fold "$FOLD" \
    --out "$RUNS/${PREFIX}_${RUN}_f${FOLD}" \
    $ARGS
