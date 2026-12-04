#!/bin/bash
#SBATCH -J extract_tv
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH -o logs/extract_tv.out
# Submit from the repository root: sbatch slurm/sub_extract.sh
set -e
source slurm/env.sh
conda activate "$CONDA_ENV"

python scripts/02_extract_task_vectors.py \
    --base facebook/wav2vec2-large-robust \
    --emo audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim \
    --asr facebook/wav2vec2-large-robust-ft-libri-960h \
    --out "$TASK_VECTORS"
